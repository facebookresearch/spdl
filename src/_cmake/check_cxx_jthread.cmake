include(CheckCXXSourceRuns)

function(check_jthread_support)

  # Build the test program with the thread library, as the real code is
  # (on older glibc, a program that starts a thread needs -pthread), and run
  # it, so that the check covers the runtime too.
  find_package(Threads REQUIRED)
  set(CMAKE_REQUIRED_LIBRARIES Threads::Threads)

  check_cxx_source_runs("
      #include <atomic>
      #include <stop_token>
      #include <thread>

      int main() {
        std::atomic<bool> stopped{false};
        {
          std::jthread t([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
              std::this_thread::yield();
            }
            stopped = true;
          });
        } // The destructor requests the stop and joins the thread.
        return stopped ? 0 : 1;
      }"

    HAS_JTHREAD)

  if (NOT HAS_JTHREAD)
     message(FATAL_ERROR
       "The C++ standard library does not provide a working std::jthread. "
       "On macOS, use a newer Xcode, or a newer CMAKE_OSX_DEPLOYMENT_TARGET "
       "(MACOSX_DEPLOYMENT_TARGET).")
  endif()
endfunction()

check_jthread_support()
