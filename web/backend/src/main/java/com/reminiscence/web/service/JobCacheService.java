package com.reminiscence.web.service;

import java.time.Instant;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;

import org.springframework.stereotype.Service;

/**
 * 内存中的 job 元数据，供 FileController 解析路径。
 * 进程重启后丢失无妨：tmp 目录仍是权威来源，cache 只是加速 lookup。
 */
@Service
public class JobCacheService {

    private final ConcurrentHashMap<String, JobMeta> cache = new ConcurrentHashMap<>();

    public void put(JobMeta meta) {
        cache.put(meta.jobId(), meta);
    }

    public Optional<JobMeta> get(String jobId) {
        return Optional.ofNullable(cache.get(jobId));
    }

    public void update(String jobId, JobMeta meta) {
        cache.put(jobId, meta);
    }

    public Instant oldestCreatedAt() {
        return cache.values().stream()
                .map(JobMeta::createdAt)
                .min(Instant::compareTo)
                .orElse(Instant.now());
    }

    public void remove(String jobId) {
        cache.remove(jobId);
    }

    public int size() {
        return cache.size();
    }
}
