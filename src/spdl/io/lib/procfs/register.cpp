/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Native procfs reader for spdl.pipeline.SystemMonitor.
 *
 * `_sample` reads the per-process and per-thread counter files of the given
 * processes, plus any extra files (cgroup, PSI), and returns them as flat
 * int64 arrays, a NUL-separated name blob and the extra files' contents.
 * `_list_pids`, `_read_parents` and `_walk_children` find the processes to
 * monitor: a process family or a process group.
 *
 * Each call releases the GIL once, for all of its file reads and parsing.
 * Reading the same files from Python releases and re-acquires the GIL around
 * every open, read and directory entry; when another thread is running Python
 * code, each re-acquisition can wait up to the interpreter's switch interval
 * (5 ms by default), so a sample of a few hundred files can take seconds.
 *
 * The record layouts are exported as PROC_FIELDS and THREAD_FIELDS and must
 * match spdl/pipeline/_linux_utils/_procfs.py, which implements the same reader
 * in Python. A value that is unavailable (missing file, missing key, no
 * permission) is reported as -1.
 *
 * Format notes (kernel-defined):
 * - stat: comm may contain spaces and parentheses, so fields are parsed after
 *   the last ')'. Fields are only ever appended, so extra ones are ignored.
 * - status, io, smaps_rollup: parsed by key; any key may be missing.
 * - task/<tid>/children requires CONFIG_PROC_CHILDREN. Without it, the caller
 *   finds the family from the ppid of every process (`_read_parents`).
 * - A process or thread can exit at any point of the walk; whatever is read
 *   up to that point is kept and the rest stays -1.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

constexpr int64_t kMissing = -1;

// Keep in sync with PROC_FIELDS / THREAD_FIELDS in
// spdl/pipeline/_linux_utils/_procfs.py.
enum Proc : int {
  P_PID,
  P_PPID,
  P_PGID,
  P_STARTTIME,
  P_MINFLT,
  P_CMINFLT,
  P_MAJFLT,
  P_CMAJFLT,
  P_UTIME,
  P_STIME,
  P_CUTIME,
  P_CSTIME,
  P_NUM_THREADS,
  P_RSS_PAGES,
  P_VM_RSS_KB,
  P_RSS_ANON_KB,
  P_RSS_FILE_KB,
  P_RSS_SHMEM_KB,
  P_VM_HWM_KB,
  P_VM_SWAP_KB,
  P_VCSW,
  P_NVCSW,
  P_RCHAR,
  P_WCHAR,
  P_SYSCR,
  P_SYSCW,
  P_READ_BYTES,
  P_WRITE_BYTES,
  P_CANCELLED_WRITE_BYTES,
  P_PSS_KB,
  P_PSS_ANON_KB,
  P_ANONYMOUS_KB,
  P_SWAP_KB,
  P_PRIVATE_CLEAN_KB,
  P_PRIVATE_DIRTY_KB,
  P_NUM_FIELDS,
};

constexpr const char* kProcFieldNames[P_NUM_FIELDS] = {
    "pid",
    "ppid",
    "pgid",
    "starttime",
    "minflt",
    "cminflt",
    "majflt",
    "cmajflt",
    "utime",
    "stime",
    "cutime",
    "cstime",
    "num_threads",
    "rss_pages",
    "vm_rss_kb",
    "rss_anon_kb",
    "rss_file_kb",
    "rss_shmem_kb",
    "vm_hwm_kb",
    "vm_swap_kb",
    "voluntary_ctxt_switches",
    "nonvoluntary_ctxt_switches",
    "rchar",
    "wchar",
    "syscr",
    "syscw",
    "read_bytes",
    "write_bytes",
    "cancelled_write_bytes",
    "pss_kb",
    "pss_anon_kb",
    "anonymous_kb",
    "swap_kb",
    "private_clean_kb",
    "private_dirty_kb",
};

enum Thread : int {
  T_PID,
  T_TID,
  T_MINFLT,
  T_MAJFLT,
  T_UTIME,
  T_STIME,
  T_PROCESSOR,
  T_VCSW,
  T_NVCSW,
  T_RUN_NS,
  T_WAIT_NS,
  T_TIMESLICES,
  T_STARTTIME,
  T_NUM_FIELDS,
};

constexpr const char* kThreadFieldNames[T_NUM_FIELDS] = {
    "pid",
    "tid",
    "minflt",
    "majflt",
    "utime",
    "stime",
    "processor",
    "voluntary_ctxt_switches",
    "nonvoluntary_ctxt_switches",
    "run_ns",
    "wait_ns",
    "timeslices",
    "starttime",
};

struct KeyIndex {
  std::string_view key;
  int index;
};

constexpr KeyIndex kProcStatusKeys[] = {
    {"VmRSS", P_VM_RSS_KB},
    {"RssAnon", P_RSS_ANON_KB},
    {"RssFile", P_RSS_FILE_KB},
    {"RssShmem", P_RSS_SHMEM_KB},
    {"VmHWM", P_VM_HWM_KB},
    {"VmSwap", P_VM_SWAP_KB},
    {"voluntary_ctxt_switches", P_VCSW},
    {"nonvoluntary_ctxt_switches", P_NVCSW},
};

constexpr KeyIndex kIoKeys[] = {
    {"rchar", P_RCHAR},
    {"wchar", P_WCHAR},
    {"syscr", P_SYSCR},
    {"syscw", P_SYSCW},
    {"read_bytes", P_READ_BYTES},
    {"write_bytes", P_WRITE_BYTES},
    {"cancelled_write_bytes", P_CANCELLED_WRITE_BYTES},
};

constexpr KeyIndex kSmapsKeys[] = {
    {"Pss", P_PSS_KB},
    {"Pss_Anon", P_PSS_ANON_KB},
    {"Anonymous", P_ANONYMOUS_KB},
    {"Swap", P_SWAP_KB},
    {"Private_Clean", P_PRIVATE_CLEAN_KB},
    {"Private_Dirty", P_PRIVATE_DIRTY_KB},
};

constexpr KeyIndex kThreadStatusKeys[] = {
    {"voluntary_ctxt_switches", T_VCSW},
    {"nonvoluntary_ctxt_switches", T_NVCSW},
};

// stat fields after the last ')': index 0 is field 3 (state).
constexpr int statIndex(int field) {
  return field - 3;
}

struct StatFields {
  int64_t ppid{kMissing};
  int64_t pgid{kMissing};
  int64_t minflt{kMissing};
  int64_t cminflt{kMissing};
  int64_t majflt{kMissing};
  int64_t cmajflt{kMissing};
  int64_t utime{kMissing};
  int64_t stime{kMissing};
  int64_t cutime{kMissing};
  int64_t cstime{kMissing};
  int64_t num_threads{kMissing};
  int64_t starttime{kMissing};
  int64_t rss{kMissing};
  int64_t processor{kMissing};
  std::string_view comm;
  bool ok{false};
};

bool readFile(const std::string& path, std::string& out) {
  out.clear();
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }
  char buf[4096];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n > 0) {
      out.append(buf, static_cast<size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    ::close(fd);
    return n == 0;
  }
}

bool parseInt(std::string_view s, int64_t& out) {
  size_t i = 0;
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) {
    ++i;
  }
  bool neg = false;
  if (i < s.size() && s[i] == '-') {
    neg = true;
    ++i;
  }
  if (i >= s.size() || s[i] < '0' || s[i] > '9') {
    return false;
  }
  int64_t v = 0;
  for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
    v = v * 10 + (s[i] - '0');
  }
  out = neg ? -v : v;
  return true;
}

StatFields parseStat(std::string_view text) {
  StatFields f;
  const size_t open = text.find('(');
  const size_t close = text.rfind(')');
  if (open == std::string_view::npos || close == std::string_view::npos ||
      close < open) {
    return f;
  }
  f.comm = text.substr(open + 1, close - open - 1);
  std::vector<std::string_view> tokens;
  tokens.reserve(52);
  size_t i = close + 1;
  while (i < text.size()) {
    while (i < text.size() && (text[i] == ' ' || text[i] == '\n')) {
      ++i;
    }
    const size_t start = i;
    while (i < text.size() && text[i] != ' ' && text[i] != '\n') {
      ++i;
    }
    if (i > start) {
      tokens.push_back(text.substr(start, i - start));
    }
  }
  auto get = [&](int field, int64_t& out) {
    const auto idx = static_cast<size_t>(statIndex(field));
    if (idx < tokens.size()) {
      parseInt(tokens[idx], out);
    }
  };
  get(4, f.ppid);
  get(5, f.pgid);
  get(10, f.minflt);
  get(11, f.cminflt);
  get(12, f.majflt);
  get(13, f.cmajflt);
  get(14, f.utime);
  get(15, f.stime);
  get(16, f.cutime);
  get(17, f.cstime);
  get(20, f.num_threads);
  get(22, f.starttime);
  get(24, f.rss);
  get(39, f.processor);
  f.ok = f.ppid != kMissing;
  return f;
}

template <size_t N>
void parseKeys(std::string_view text, const KeyIndex (&keys)[N], int64_t* out) {
  size_t pos = 0;
  while (pos < text.size()) {
    size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) {
      eol = text.size();
    }
    const std::string_view line = text.substr(pos, eol - pos);
    pos = eol + 1;
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
      continue;
    }
    const std::string_view key = line.substr(0, colon);
    for (const auto& k : keys) {
      if (k.key == key) {
        int64_t v;
        if (parseInt(line.substr(colon + 1), v)) {
          out[k.index] = v;
        }
        break;
      }
    }
  }
}

bool isNumeric(const char* name) {
  if (*name == '\0') {
    return false;
  }
  for (const char* c = name; *c; ++c) {
    if (*c < '0' || *c > '9') {
      return false;
    }
  }
  return true;
}

std::vector<int64_t> listNumericDir(const std::string& path) {
  std::vector<int64_t> ids;
  DIR* dir = ::opendir(path.c_str());
  if (dir == nullptr) {
    return ids;
  }
  while (const dirent* ent = ::readdir(dir)) {
    if (isNumeric(ent->d_name)) {
      ids.push_back(std::strtoll(ent->d_name, nullptr, 10));
    }
  }
  ::closedir(dir);
  // Directory order depends on the filesystem; ``/proc`` lists IDs ascending.
  std::sort(ids.begin(), ids.end());
  return ids;
}

struct Result {
  std::vector<int64_t> procs;
  std::vector<int64_t> threads;
  std::string names; // Process names, then thread names, NUL-terminated.
  std::string threadNames;
};

std::string pidDir(const std::string& root, int64_t pid) {
  return root + "/" + std::to_string(pid);
}

void readThreads(
    const std::string& root,
    int64_t pid,
    Result& r,
    std::string& buf) {
  const std::string taskDir = pidDir(root, pid) + "/task";
  for (const int64_t tid : listNumericDir(taskDir)) {
    const std::string dir = taskDir + "/" + std::to_string(tid);
    if (!readFile(dir + "/stat", buf)) {
      continue;
    }
    const StatFields f = parseStat(buf);
    if (!f.ok) {
      continue;
    }
    int64_t rec[T_NUM_FIELDS];
    std::fill(std::begin(rec), std::end(rec), kMissing);
    rec[T_PID] = pid;
    rec[T_TID] = tid;
    rec[T_MINFLT] = f.minflt;
    rec[T_MAJFLT] = f.majflt;
    rec[T_UTIME] = f.utime;
    rec[T_STIME] = f.stime;
    rec[T_PROCESSOR] = f.processor;
    rec[T_STARTTIME] = f.starttime;
    r.threadNames.append(f.comm);
    r.threadNames.push_back('\0');
    if (readFile(dir + "/status", buf)) {
      parseKeys(buf, kThreadStatusKeys, rec);
    }
    if (readFile(dir + "/schedstat", buf)) {
      const char* p = buf.c_str();
      char* end = nullptr;
      for (const int i : {T_RUN_NS, T_WAIT_NS, T_TIMESLICES}) {
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
          break;
        }
        rec[i] = v;
        p = end;
      }
    }
    r.threads.insert(r.threads.end(), std::begin(rec), std::end(rec));
  }
}

bool readProcess(
    const std::string& root,
    int64_t pid,
    bool smapsRollup,
    Result& r,
    std::string& buf) {
  const std::string dir = pidDir(root, pid);
  if (!readFile(dir + "/stat", buf)) {
    return false;
  }
  const StatFields f = parseStat(buf);
  if (!f.ok) {
    return false;
  }
  int64_t rec[P_NUM_FIELDS];
  std::fill(std::begin(rec), std::end(rec), kMissing);
  rec[P_PID] = pid;
  rec[P_PPID] = f.ppid;
  rec[P_PGID] = f.pgid;
  rec[P_STARTTIME] = f.starttime;
  rec[P_MINFLT] = f.minflt;
  rec[P_CMINFLT] = f.cminflt;
  rec[P_MAJFLT] = f.majflt;
  rec[P_CMAJFLT] = f.cmajflt;
  rec[P_UTIME] = f.utime;
  rec[P_STIME] = f.stime;
  rec[P_CUTIME] = f.cutime;
  rec[P_CSTIME] = f.cstime;
  rec[P_NUM_THREADS] = f.num_threads;
  rec[P_RSS_PAGES] = f.rss;
  r.names.append(f.comm);
  r.names.push_back('\0');
  if (readFile(dir + "/status", buf)) {
    parseKeys(buf, kProcStatusKeys, rec);
  }
  if (readFile(dir + "/io", buf)) {
    parseKeys(buf, kIoKeys, rec);
  }
  if (smapsRollup && readFile(dir + "/smaps_rollup", buf)) {
    parseKeys(buf, kSmapsKeys, rec);
  }
  r.procs.insert(r.procs.end(), std::begin(rec), std::end(rec));
  return true;
}

Result sample(
    const std::string& root,
    const std::vector<int64_t>& pids,
    bool threads,
    bool smapsRollup) {
  Result r;
  std::string buf;
  buf.reserve(4096);
  for (const int64_t pid : pids) {
    if (readProcess(root, pid, smapsRollup, r, buf) && threads) {
      readThreads(root, pid, r, buf);
    }
  }
  r.names.append(r.threadNames);
  return r;
}

// (ppid, pgid) per process, flattened.
std::vector<int64_t> readParents(
    const std::string& root,
    const std::vector<int64_t>& pids) {
  std::vector<int64_t> out;
  out.reserve(2 * pids.size());
  std::string buf;
  for (const int64_t pid : pids) {
    // The leader thread's stat carries the process's ppid and pgid without
    // summing the counters of every thread, which the process-level stat does.
    const std::string p = pidDir(root, pid) + "/task/" + std::to_string(pid);
    StatFields f;
    if (readFile(p + "/stat", buf)) {
      f = parseStat(buf);
    }
    out.push_back(f.ppid);
    out.push_back(f.pgid);
  }
  return out;
}

// BFS over task/<tid>/children. Empty if the kernel lacks those files.
std::vector<int64_t> walkChildren(const std::string& root, int64_t rootPid) {
  std::vector<int64_t> out;
  const std::string probe =
      pidDir(root, rootPid) + "/task/" + std::to_string(rootPid) + "/children";
  if (::access(probe.c_str(), R_OK) != 0) {
    return out;
  }
  std::unordered_set<int64_t> seen{rootPid};
  std::deque<int64_t> queue{rootPid};
  std::string buf;
  while (!queue.empty()) {
    const int64_t pid = queue.front();
    queue.pop_front();
    out.push_back(pid);
    const std::string taskDir = pidDir(root, pid) + "/task";
    for (const int64_t tid : listNumericDir(taskDir)) {
      if (!readFile(taskDir + "/" + std::to_string(tid) + "/children", buf)) {
        continue;
      }
      const char* p = buf.c_str();
      char* end = nullptr;
      for (long long c = std::strtoll(p, &end, 10); end != p;
           c = std::strtoll(p, &end, 10)) {
        p = end;
        if (seen.insert(c).second) {
          queue.push_back(c);
        }
      }
    }
  }
  return out;
}

PyObject* toBytes(const std::vector<int64_t>& v) {
  return PyBytes_FromStringAndSize(
      reinterpret_cast<const char*>(v.data()),
      static_cast<Py_ssize_t>(v.size() * sizeof(int64_t)));
}

bool toPids(PyObject* seq, std::vector<int64_t>& out) {
  PyObject* fast = PySequence_Fast(seq, "pids must be a sequence of int");
  if (fast == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  out.reserve(static_cast<size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    const long long v = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
    if (v == -1 && PyErr_Occurred()) {
      Py_DECREF(fast);
      return false;
    }
    out.push_back(v);
  }
  Py_DECREF(fast);
  return true;
}

// Run `fn` without the GIL. Returns false (with MemoryError set) on failure.
template <typename F>
bool withoutGil(F&& fn) {
  bool ok = true;
  PyThreadState* state = PyEval_SaveThread();
  try {
    fn();
  } catch (const std::exception&) {
    ok = false;
  }
  PyEval_RestoreThread(state);
  if (!ok) {
    PyErr_NoMemory();
  }
  return ok;
}

bool toStrings(PyObject* seq, std::vector<std::string>& out) {
  PyObject* fast = PySequence_Fast(seq, "paths must be a sequence of str");
  if (fast == nullptr) {
    return false;
  }
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  for (Py_ssize_t i = 0; i < n; ++i) {
    Py_ssize_t size = 0;
    const char* s =
        PyUnicode_AsUTF8AndSize(PySequence_Fast_GET_ITEM(fast, i), &size);
    if (s == nullptr) {
      Py_DECREF(fast);
      return false;
    }
    out.emplace_back(s, static_cast<size_t>(size));
  }
  Py_DECREF(fast);
  return true;
}

// Contents of each file, or None if it cannot be read.
// NOLINTNEXTLINE(facebook-hte-NullableReturn): OSS build has no folly
PyObject* toFileTuple(const std::vector<std::optional<std::string>>& files) {
  PyObject* t = PyTuple_New(static_cast<Py_ssize_t>(files.size()));
  if (t == nullptr) {
    return nullptr;
  }
  for (size_t i = 0; i < files.size(); ++i) {
    PyObject* item = nullptr;
    if (files[i].has_value()) {
      item = PyBytes_FromStringAndSize(
          files[i]->data(), static_cast<Py_ssize_t>(files[i]->size()));
      if (item == nullptr) {
        Py_DECREF(t);
        return nullptr;
      }
    } else {
      item = Py_NewRef(Py_None);
    }
    PyTuple_SET_ITEM(t, static_cast<Py_ssize_t>(i), item);
  }
  return t;
}

std::vector<std::optional<std::string>> readFiles(
    const std::vector<std::string>& paths) {
  std::vector<std::optional<std::string>> out;
  out.reserve(paths.size());
  std::string buf;
  for (const auto& p : paths) {
    out.push_back(
        readFile(p, buf) ? std::optional<std::string>{buf} : std::nullopt);
  }
  return out;
}

// NOLINTNEXTLINE(facebook-hte-NullableReturn): OSS build has no folly
PyObject* pySample(PyObject*, PyObject* args, PyObject* kwargs) {
  static const char* kwlist[] = {
      "pids", "threads", "smaps_rollup", "proc_root", "files", nullptr};
  PyObject* pidSeq = nullptr;
  int threads = 1;
  int smaps = 0;
  const char* procRoot = "/proc";
  PyObject* fileSeq = nullptr;
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "O|ppsO",
          const_cast<char**>(kwlist),
          &pidSeq,
          &threads,
          &smaps,
          &procRoot,
          &fileSeq)) {
    return nullptr;
  }
  std::vector<int64_t> pids;
  std::vector<std::string> paths;
  if (!toPids(pidSeq, pids) ||
      (fileSeq != nullptr && !toStrings(fileSeq, paths))) {
    return nullptr;
  }
  const std::string root{procRoot};
  Result r;
  std::vector<std::optional<std::string>> files;
  if (!withoutGil([&] {
        r = sample(root, pids, threads != 0, smaps != 0);
        files = readFiles(paths);
      })) {
    return nullptr;
  }
  PyObject* procs = toBytes(r.procs);
  PyObject* thr = toBytes(r.threads);
  PyObject* names = PyBytes_FromStringAndSize(
      r.names.data(), static_cast<Py_ssize_t>(r.names.size()));
  PyObject* contents = toFileTuple(files);
  if (procs == nullptr || thr == nullptr || names == nullptr ||
      contents == nullptr) {
    Py_XDECREF(procs);
    Py_XDECREF(thr);
    Py_XDECREF(names);
    Py_XDECREF(contents);
    return nullptr;
  }
  return Py_BuildValue("(NNNN)", procs, thr, names, contents);
}

// NOLINTNEXTLINE(facebook-hte-NullableReturn): OSS build has no folly
PyObject* pyListPids(PyObject*, PyObject* args) {
  const char* procRoot = "/proc";
  if (!PyArg_ParseTuple(args, "|s", &procRoot)) {
    return nullptr;
  }
  const std::string root{procRoot};
  std::vector<int64_t> pids;
  if (!withoutGil([&] { pids = listNumericDir(root); })) {
    return nullptr;
  }
  return toBytes(pids);
}

// NOLINTNEXTLINE(facebook-hte-NullableReturn): OSS build has no folly
PyObject* pyReadParents(PyObject*, PyObject* args) {
  PyObject* pidSeq = nullptr;
  const char* procRoot = "/proc";
  if (!PyArg_ParseTuple(args, "O|s", &pidSeq, &procRoot)) {
    return nullptr;
  }
  std::vector<int64_t> pids;
  if (!toPids(pidSeq, pids)) {
    return nullptr;
  }
  const std::string root{procRoot};
  std::vector<int64_t> parents;
  if (!withoutGil([&] { parents = readParents(root, pids); })) {
    return nullptr;
  }
  return toBytes(parents);
}

// NOLINTNEXTLINE(facebook-hte-NullableReturn): OSS build has no folly
PyObject* pyWalkChildren(PyObject*, PyObject* args) {
  long long rootPid = 0;
  const char* procRoot = "/proc";
  if (!PyArg_ParseTuple(args, "L|s", &rootPid, &procRoot)) {
    return nullptr;
  }
  const std::string root{procRoot};
  std::vector<int64_t> pids;
  if (!withoutGil([&] { pids = walkChildren(root, rootPid); })) {
    return nullptr;
  }
  if (pids.empty()) {
    Py_RETURN_NONE;
  }
  return toBytes(pids);
}

// NOLINTNEXTLINE(facebook-hte-NullableReturn): OSS build has no folly
PyObject* namesTuple(const char* const* names, int n) {
  PyObject* t = PyTuple_New(n);
  if (t == nullptr) {
    return nullptr;
  }
  for (int i = 0; i < n; ++i) {
    PyObject* s = PyUnicode_FromString(names[i]);
    if (s == nullptr) {
      Py_DECREF(t);
      return nullptr;
    }
    PyTuple_SET_ITEM(t, i, s);
  }
  return t;
}

int execModule(PyObject* module) {
  PyObject* proc = namesTuple(kProcFieldNames, P_NUM_FIELDS);
  if (proc == nullptr || PyModule_AddObject(module, "PROC_FIELDS", proc) < 0) {
    Py_XDECREF(proc);
    return -1;
  }
  PyObject* thr = namesTuple(kThreadFieldNames, T_NUM_FIELDS);
  if (thr == nullptr || PyModule_AddObject(module, "THREAD_FIELDS", thr) < 0) {
    Py_XDECREF(thr);
    return -1;
  }
  return 0;
}

PyMethodDef methods[] = {
    {"_sample",
     reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(pySample)),
     METH_VARARGS | METH_KEYWORDS,
     "_sample(pids, threads=True, smaps_rollup=False, proc_root='/proc', "
     "files=()) -> (bytes, bytes, bytes, tuple[bytes | None, ...])\n\n"
     "Read the counters of the given processes and their threads, and the "
     "contents of `files`, without holding the GIL. Returns the process "
     "records and the thread records as native-endian int64 arrays laid out "
     "by PROC_FIELDS and THREAD_FIELDS (-1 marks an unavailable value), the "
     "process names followed by the thread names as NUL-terminated strings, "
     "and the contents of each file (None if unreadable). A process that "
     "cannot be read is skipped."},
    {"_list_pids",
     pyListPids,
     METH_VARARGS,
     "_list_pids(proc_root='/proc') -> bytes\n\n"
     "The numeric entries of proc_root as an int64 array."},
    {"_read_parents",
     pyReadParents,
     METH_VARARGS,
     "_read_parents(pids, proc_root='/proc') -> bytes\n\n"
     "Parent PID and process group ID of each given process, as an int64 "
     "array of (ppid, pgid) pairs (-1 if unreadable)."},
    {"_walk_children",
     pyWalkChildren,
     METH_VARARGS,
     "_walk_children(root_pid, proc_root='/proc') -> bytes | None\n\n"
     "The root and its descendants, found through the task/<tid>/children "
     "files, as an int64 array in breadth-first order. None if the kernel "
     "does not provide those files."},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef_Slot moduleSlots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(execModule)},
#if PY_VERSION_HEX >= 0x030C0000
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
#endif
#if PY_VERSION_HEX >= 0x030D0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, nullptr}};

PyModuleDef moduleDef = {
    PyModuleDef_HEAD_INIT,
    "_procfs",
    nullptr,
    0,
    methods,
    moduleSlots,
    nullptr,
    nullptr,
    nullptr};
} // namespace

PyMODINIT_FUNC PyInit__procfs();

PyMODINIT_FUNC PyInit__procfs() {
  return PyModuleDef_Init(&moduleDef);
}
