/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "libspdl/ffmpeg/detail/codec_context_release.h"

#include <libspdl/core/packets.h>
#include <libspdl/core/types.h>
#include <libspdl/ffmpeg/conversion.h>
#include <libspdl/ffmpeg/decoder.h>
#include <libspdl/ffmpeg/demuxing.h>
#include <libspdl/ffmpeg/frames.h>

#include "libspdl/ffmpeg/detail/containers.h"
#include "libspdl/ffmpeg/detail/ctx_utils.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifdef BUCK_BUILD
#include <libspdl/tests/fb/test_utils.h>
#else
namespace spdl::core::test {
namespace {
std::string getTestDataPath(const std::string& filename) {
  return std::string(TEST_DATA_DIR) + "/" + filename;
}
} // namespace
} // namespace spdl::core::test
#endif

namespace spdl::core::detail {
namespace {

#if defined(__SANITIZE_THREAD__)
constexpr bool kThreadSanitizer = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
constexpr bool kThreadSanitizer = true;
#else
constexpr bool kThreadSanitizer = false;
#endif
#else
constexpr bool kThreadSanitizer = false;
#endif

// The decoded frames: their bytes and their pts.
struct Decoded {
  std::vector<uint8_t> data;
  std::vector<int64_t> pts;

  bool operator==(const Decoded&) const = default;
};

DecodeConfig with_threads(int threads) {
  return DecodeConfig{
      .decoder_options = OptionDict{{"threads", std::to_string(threads)}}};
}

VideoPacketsPtr demux() {
  return make_demuxer(test::getTestDataPath("test_video.mp4"))
      ->demux_window<MediaType::Video>();
}

Decoded to_decoded(const VideoFrames& frames) {
  auto buffer = convert_frames<MediaType::Video>(&frames);
  const auto size = std::accumulate(
      buffer->shape.begin(),
      buffer->shape.end(),
      buffer->depth,
      std::multiplies<>());
  Decoded ret;
  ret.data.resize(size);
  std::memcpy(ret.data.data(), buffer->data(), size);
  ret.pts = frames.get_frames_metadata()->pts;
  return ret;
}

// Decodes the test video. The decoder is destroyed before the call returns.
Decoded decode(int threads) {
  auto packets = demux();
  Decoder<MediaType::Video> decoder(
      *packets->codec, with_threads(threads), std::nullopt);
  return to_decoded(*decoder.decode_packets(std::move(packets)));
}

ReleaseStats operator-(const ReleaseStats& a, const ReleaseStats& b) {
  return {
      .num_background = a.num_background - b.num_background,
      .num_inline = a.num_inline - b.num_inline};
}

// The threads of this process that free decoder contexts.
int count_release_threads() {
#ifdef __linux__
  int ret = 0;
  for (const auto& task :
       std::filesystem::directory_iterator("/proc/self/task")) {
    std::ifstream comm{task.path() / "comm"};
    std::string name;
    std::getline(comm, name);
    ret += name == "spdl_ctx_free";
  }
  return ret;
#else
  return -1;
#endif
}

class CodecContextReleaseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    set_background_release(true);
  }

  void TearDown() override {
    set_background_release(true);
  }
};

TEST_F(CodecContextReleaseTest, FreesContextsInTheBackground) {
  const auto before = wait_codec_context_releases();

  for (int i = 0; i < 4; ++i) {
    decode(4);
  }

  const auto freed = wait_codec_context_releases() - before;
  EXPECT_EQ(freed.num_background, 4u);
  EXPECT_EQ(freed.num_inline, 0u);
}

// A context without decoder threads is fast to free, so the calling thread
// frees it.
TEST_F(CodecContextReleaseTest, FreesContextsWithoutThreadsOnTheCallingThread) {
  const auto before = wait_codec_context_releases();

  for (int i = 0; i < 4; ++i) {
    decode(1);
  }

  const auto freed = wait_codec_context_releases() - before;
  EXPECT_EQ(freed.num_background, 0u);
  EXPECT_EQ(freed.num_inline, 4u);
}

TEST_F(CodecContextReleaseTest, FreesContextsOnTheCallingThreadWhenOff) {
  set_background_release(false);
  const auto before = wait_codec_context_releases();

  for (int i = 0; i < 4; ++i) {
    decode(4);
  }

  const auto freed = wait_codec_context_releases() - before;
  EXPECT_EQ(freed.num_background, 0u);
  EXPECT_EQ(freed.num_inline, 4u);
  EXPECT_FALSE(is_background_release_enabled());
}

TEST_F(CodecContextReleaseTest, GivesTheSameFramesInBothSettings) {
  set_background_release(false);
  const auto expected = decode(4);
  set_background_release(true);

  const auto got = decode(4);

  EXPECT_EQ(got, expected);
}

TEST_F(CodecContextReleaseTest, StopsItsThreadsWhenTurnedOff) {
  if (count_release_threads() < 0) {
    GTEST_SKIP() << "Counting threads needs /proc.";
  }
  decode(2);
  wait_codec_context_releases();
  EXPECT_EQ(count_release_threads(), kNumReleaseThreads);

  set_background_release(false);

  // `set_background_release(false)` joins the threads, but the kernel removes
  // a thread from /proc/self/task a little after the join returns.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (count_release_threads() > 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(count_release_threads(), 0);
}

// A decoder whose decoding call fails is destroyed later. Its context must
// still be freed.
TEST_F(CodecContextReleaseTest, FreesTheContextAfterADecodingError) {
  const auto before = wait_codec_context_releases();
  auto packets = demux();
  // Corrupt the packets after the key frame. The decoder rejects them, so
  // the last frame is not decoded and the call fails.
  const auto& pkts = get_packets(packets->pkts);
  for (size_t i = 1; i < pkts.size(); ++i) {
    std::memset(pkts[i]->data, 0xA5, static_cast<size_t>(pkts[i]->size));
  }
  const auto last = static_cast<int64_t>(pkts.size()) - 1;
  auto cfg = with_threads(4);
  cfg.decoder_options->emplace("err_detect", "explode");

  {
    Decoder<MediaType::Video> decoder(*packets->codec, cfg, std::nullopt);
    EXPECT_THROW(
        decoder.decode_packets(
            std::move(packets), std::vector<int64_t>{0, last}),
        std::exception);
  }

  const auto freed = wait_codec_context_releases() - before;
  EXPECT_EQ(freed.num_background + freed.num_inline, 1u);
}

// When the background threads fall behind, the calling thread frees the
// contexts, so at most `kMaxPendingReleases` contexts wait.
TEST_F(CodecContextReleaseTest, FreesOnTheCallingThreadWhenTheQueueIsFull) {
  constexpr uint64_t kNumContexts = 64;
  auto packets = demux();
  std::vector<AVCodecContextPtr> contexts;
  contexts.reserve(kNumContexts);
  for (uint64_t i = 0; i < kNumContexts; ++i) {
    contexts.push_back(get_decode_codec_ctx_ptr(
        get_codecpar(*packets->codec),
        packets->codec->get_time_base(),
        std::nullopt,
        OptionDict{{"threads", "16"}}));
  }
  const auto before = wait_codec_context_releases();

  for (auto& ctx : contexts) {
    release_codec_context(std::move(ctx));
  }

  const auto freed = wait_codec_context_releases() - before;
  EXPECT_EQ(freed.num_background + freed.num_inline, kNumContexts);
  EXPECT_GT(freed.num_inline, 0u);
  EXPECT_GE(freed.num_background, static_cast<uint64_t>(kMaxPendingReleases));
}

TEST_F(CodecContextReleaseTest, IsSafeUnderConcurrentCallers) {
  constexpr int kNumCallers = 16;
  constexpr int kNumCalls = 8;
  constexpr uint64_t kTotal = kNumCallers * kNumCalls;
  const std::vector<int> threads{1, 2, 4};
  std::vector<Decoded> expected;
  expected.reserve(threads.size());
  for (auto t : threads) {
    expected.push_back(decode(t));
  }
  const auto before = wait_codec_context_releases();

  std::atomic<int> mismatches{0};
  std::vector<std::thread> callers;
  callers.reserve(kNumCallers);
  for (int c = 0; c < kNumCallers; ++c) {
    callers.emplace_back([&, c] {
      for (int i = 0; i < kNumCalls; ++i) {
        const auto k = static_cast<size_t>(c + i) % threads.size();
        if (!(decode(threads[k]) == expected[k])) {
          ++mismatches;
        }
      }
    });
  }
  for (auto& caller : callers) {
    caller.join();
  }

  EXPECT_EQ(mismatches, 0);
  const auto freed = wait_codec_context_releases() - before;
  EXPECT_EQ(freed.num_background + freed.num_inline, kTotal);
}

#ifdef __linux__
// A child process made by `fork` while contexts wait in the parent can still
// decode and free contexts.
TEST_F(CodecContextReleaseTest, WorksInAForkedChild) {
  if (kThreadSanitizer) {
    GTEST_SKIP() << "ThreadSanitizer stops a forked child that starts threads.";
  }
  const auto expected = decode(4);
  std::vector<AVCodecContextPtr> contexts;
  {
    auto packets = demux();
    for (int i = 0; i < kMaxPendingReleases; ++i) {
      contexts.push_back(get_decode_codec_ctx_ptr(
          get_codecpar(*packets->codec),
          packets->codec->get_time_base(),
          std::nullopt,
          OptionDict{{"threads", "16"}}));
    }
  }
  for (auto& ctx : contexts) {
    release_codec_context(std::move(ctx));
  }

  const pid_t pid = fork();
  if (pid == 0) {
    // A hang ends the child with SIGALRM.
    alarm(60);
    const bool same = decode(4) == expected;
    const auto stats = wait_codec_context_releases();
    _exit(same && stats.num_background + stats.num_inline == 1 ? 0 : 1);
  }
  ASSERT_GT(pid, 0);
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(WIFEXITED(status)) << "status: " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
#endif

} // namespace
} // namespace spdl::core::detail
