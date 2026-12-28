/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <libspdl/core/storage.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace spdl::core {
namespace {

int& deallocations_a() {
  static int value = 0;
  return value;
}

int& deallocations_b() {
  static int value = 0;
  return value;
}

void* allocate(size_t size) {
  return ::operator new(size);
}

void deallocate_a(void* ptr) {
  ++deallocations_a();
  ::operator delete(ptr);
}

void deallocate_b(void* ptr) {
  ++deallocations_b();
  ::operator delete(ptr);
}

TEST(CPUStorageTest, DefaultConstructionIsSafe) {
  CPUStorage storage;

  EXPECT_EQ(storage.data(), nullptr);
  EXPECT_EQ(storage.size, 0);
  EXPECT_FALSE(storage.is_pinned());
}

TEST(CPUStorageTest, MoveConstructionTransfersAllState) {
  deallocations_a() = 0;
  void* data = nullptr;
  {
    CPUStorage source(32, allocate, deallocate_a, true);
    data = source.data();

    CPUStorage destination(std::move(source));

    EXPECT_EQ(destination.data(), data);
    EXPECT_EQ(destination.size, 32);
    EXPECT_TRUE(destination.is_pinned());
    EXPECT_EQ(source.data(), nullptr); // NOLINT(bugprone-use-after-move)
    EXPECT_EQ(source.size, 0); // NOLINT(bugprone-use-after-move)
    EXPECT_FALSE(source.is_pinned()); // NOLINT(bugprone-use-after-move)
  }
  EXPECT_EQ(deallocations_a(), 1);
}

TEST(CPUStorageTest, MoveAssignmentTransfersAllStateAndOwnership) {
  deallocations_a() = 0;
  deallocations_b() = 0;
  {
    CPUStorage source(32, allocate, deallocate_a, true);
    CPUStorage destination(8, allocate, deallocate_b, false);
    void* source_data = source.data();

    destination = std::move(source);

    EXPECT_EQ(destination.data(), source_data);
    EXPECT_EQ(destination.size, 32);
    EXPECT_TRUE(destination.is_pinned());
  }
  EXPECT_EQ(deallocations_a(), 1);
  EXPECT_EQ(deallocations_b(), 1);
}

TEST(CPUStorageTest, ReusesFreedLargeBuffers) {
  // A freed large buffer is given again to a buffer that fits.
  constexpr size_t size = (size_t{3} << 20) + 123;
  auto first = std::make_unique<CPUStorage>(size);
  void* const data = first->data();
  first.reset();
  auto second = std::make_unique<CPUStorage>(size - 100);
  EXPECT_EQ(second->data(), data);
  // A buffer more than twice as large as needed is not given.
  second.reset();
  const CPUStorage other{size / 3};
  EXPECT_NE(other.data(), data);
}

TEST(CPUStorageTest, KeepsFewFreedBuffers) {
  // At most 4 freed buffers are kept.
  constexpr size_t size = (size_t{5} << 20) + 321;
  std::vector<std::unique_ptr<CPUStorage>> storages;
  std::vector<void*> freed;
  for (int i = 0; i < 6; ++i) {
    storages.push_back(std::make_unique<CPUStorage>(size));
    freed.push_back(storages.back()->data());
  }
  // Free them in the order of `freed`. (The order in which `clear()` destroys
  // the elements is not specified.)
  for (auto& storage : storages) {
    storage.reset();
  }
  storages.clear();
  std::vector<void*> again;
  for (int i = 0; i < 6; ++i) {
    storages.push_back(std::make_unique<CPUStorage>(size));
    again.push_back(storages.back()->data());
  }
  // The 4 freed last are given again, most recently freed first. (The other
  // 2 went back to the allocator, which can give their memory again too.)
  const std::vector<void*> expected{freed[5], freed[4], freed[3], freed[2]};
  EXPECT_EQ(std::vector<void*>(again.begin(), again.begin() + 4), expected);
}

} // namespace
} // namespace spdl::core
