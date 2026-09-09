package com.reminiscence.web.service;

import java.time.Instant;
import java.nio.file.Path;

/**
 * 单次修复任务的磁盘路径与状态。
 * restoredPath 在 SUCCESS 前为 null；FAILED 时 errorMessage 供日志，不一定回传前端。
 */
public record JobMeta(
        String jobId,
        Path jobDir,
        Path originalPath,
        Path restoredPath,
        Instant createdAt,
        JobStatus status,
        String errorMessage
) {
    public enum JobStatus {
        PROCESSING,
        SUCCESS,
        FAILED
    }
}
