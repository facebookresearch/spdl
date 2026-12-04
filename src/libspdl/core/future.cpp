/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifdef _WIN32
// Before any header that may include <windows.h> (e.g. glog), which would
// otherwise bring in <winsock.h>, which conflicts with <winsock2.h>.
#include <winsock2.h>
#endif

#include <libspdl/core/future.h>

#include "libspdl/core/detail/format.h"
#include "libspdl/core/detail/logging.h"

#include <atomic>
#include <cerrno>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#ifdef __linux__
#include <sys/eventfd.h>
#endif

namespace spdl::core {

namespace detail {
uint64_t next_future_id() {
  static std::atomic<uint64_t> next{1};
  return next++;
}
} // namespace detail

namespace {
// Send one byte without blocking. A full socket buffer means the reader is
// already woken up, and a closed peer means the event loop is gone, so
// failures are ignored.
void signal_socket(uintptr_t socket) {
  const char one = 1;
#ifdef _WIN32
  (void)::send((SOCKET)socket, &one, 1, 0);
#else
  int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
  flags |= MSG_NOSIGNAL;
#endif
  (void)!::send(static_cast<int>(socket), &one, 1, flags);
#endif
}
} // namespace

struct CompletionQueue::State {
  static constexpr uintptr_t kNoSocket = ~uintptr_t{0};

  int read_fd = -1;
  int write_fd = -1;
  // Owned and closed by `close`. `kNoSocket` when signalling through fds.
  uintptr_t socket = kNoSocket;
  std::mutex mutex;
  bool closed = false;
  std::vector<uint64_t> ready;

  State() = default;
  State(const State&) = delete;
  State& operator=(const State&) = delete;
  State(State&&) = delete;
  State& operator=(State&&) = delete;
  ~State() {
    close();
  }

  void close() {
    std::lock_guard<std::mutex> lock{mutex};
    if (closed) {
      return;
    }
    closed = true;
#ifdef _WIN32
    if (socket != kNoSocket) {
      closesocket((SOCKET)socket);
    }
#else
    if (socket != kNoSocket) {
      ::close(static_cast<int>(socket));
    } else {
      if (write_fd != read_fd) {
        ::close(write_fd);
      }
      ::close(read_fd);
    }
#endif
    read_fd = write_fd = -1;
    ready.clear();
  }
};

CompletionQueue::CompletionQueue() : state_(std::make_shared<State>()) {
#if defined(_WIN32)
  throw std::invalid_argument(
      "A socket is required to signal completions on Windows.");
#elif defined(__linux__)
  const int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (fd < 0) {
    state_->closed = true;
    SPDL_FAIL(
        detail::format(
            "Failed to create an eventfd: {}",
            std::system_category().message(errno)));
  }
  state_->read_fd = state_->write_fd = fd;
#else
  int fds[2];
  if (pipe(fds) != 0) {
    state_->closed = true;
    SPDL_FAIL(
        detail::format(
            "Failed to create a pipe: {}",
            std::system_category().message(errno)));
  }
  for (int fd : fds) {
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
    fcntl(fd, F_SETFD, FD_CLOEXEC);
  }
  state_->read_fd = fds[0];
  state_->write_fd = fds[1];
#endif
}

CompletionQueue::CompletionQueue(uintptr_t socket)
    : state_(std::make_shared<State>()) {
  state_->socket = socket;
  // `push` sends while holding the lock, so the send must never block.
#ifdef _WIN32
  u_long non_blocking = 1;
  if (ioctlsocket((SOCKET)socket, FIONBIO, &non_blocking) != 0) {
#else
  const int flags = fcntl(static_cast<int>(socket), F_GETFL);
  if (flags < 0 ||
      fcntl(static_cast<int>(socket), F_SETFL, flags | O_NONBLOCK) != 0) {
#endif
    throw std::runtime_error(
        "Failed to make the completion socket non-blocking.");
  }
}

void CompletionQueue::close() const {
  state_->close();
}

int CompletionQueue::fileno() const {
  std::lock_guard<std::mutex> lock{state_->mutex};
  return state_->read_fd;
}

void CompletionQueue::push(uint64_t id) const {
  auto& s = *state_;
  // The signal is sent under the lock, so that it never reaches a closed (or
  // reused) descriptor.
  std::lock_guard<std::mutex> lock{s.mutex};
  if (s.closed) {
    return;
  }
  s.ready.push_back(id);
  if (s.socket != State::kNoSocket) {
    signal_socket(s.socket);
    return;
  }
#ifndef _WIN32
#ifdef __linux__
  const uint64_t one = 1;
#else
  const char one = 1;
#endif
  auto ret = write(s.write_fd, &one, sizeof(one));
  // EAGAIN means the descriptor is already readable, which is enough.
  if (ret < 0 && errno != EAGAIN) {
    SPDL_LOG(ERROR) << "Failed to signal a completion: "
                    << std::system_category().message(errno);
  }
#endif
}

std::vector<uint64_t> CompletionQueue::drain() const {
  auto& s = *state_;
  std::vector<uint64_t> ret;
  std::lock_guard<std::mutex> lock{s.mutex};
  // In socket mode, the event loop reads the socket itself.
  if (!s.closed && s.socket == State::kNoSocket) {
#if defined(__linux__)
    uint64_t value = 0;
    (void)!read(s.read_fd, &value, sizeof(value));
#elif !defined(_WIN32)
    char buf[256];
    while (read(s.read_fd, buf, sizeof(buf)) > 0) {
    }
#endif
  }
  ret.swap(s.ready);
  return ret;
}

} // namespace spdl::core
