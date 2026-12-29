// armlfm3.cpp - minimal pthread thread pool
// SPDX-License-Identifier: MIT
#include "threadpool.h"

namespace af3 {

ThreadPool::ThreadPool(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    n_threads_ = n_threads;
    workers_.reserve((size_t)(n_threads - 1));
    for (int t = 1; t < n_threads; t++) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
        generation_++;
    }
    cv_start_.notify_all();
    for (auto & w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::worker_loop(int tid) {
    u64 seen = 0;
    while (true) {
        const std::function<void(int, i64, i64)> * job = nullptr;
        i64 total = 0;
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_start_.wait(lk, [&]() { return generation_ != seen || stop_; });
            if (stop_) return;
            seen = generation_;
            job = job_;
            total = job_total_;
        }
        i64 begin = total * tid / n_threads_;
        i64 end = total * (tid + 1) / n_threads_;
        if (begin < end) (*job)(tid, begin, end);
        {
            std::lock_guard<std::mutex> lk(m_);
            pending_--;
            if (pending_ == 0) cv_done_.notify_all();
        }
    }
}

void ThreadPool::parallel_for(i64 total, const std::function<void(int tid, i64 begin, i64 end)> & fn) const {
    if (total <= 0) return;
    if (n_threads_ == 1 || total == 1) {
        fn(0, 0, total);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(m_);
        job_ = &fn;
        job_total_ = total;
        pending_ = n_threads_ - 1;
        generation_++;
    }
    cv_start_.notify_all();
    fn(0, 0, total / n_threads_);
    {
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [&]() { return pending_ == 0; });
        job_ = nullptr;
    }
}

} // namespace af3
