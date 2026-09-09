package com.reminiscence.web.service;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.Locale;

import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClientException;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

import com.reminiscence.web.config.ModelProperties;
import com.reminiscence.web.config.UploadProperties;
import com.reminiscence.web.dto.ModelRestoreRequest;
import com.reminiscence.web.dto.ModelRestoreResponse;
import com.reminiscence.web.dto.RestoreResponseDto;
import com.reminiscence.web.service.JobMeta.JobStatus;

/**
 * 上传 → 落盘 → 调 Model → 回写结果。
 * job_id 贯穿全程，原图与修复图绑定同一 tmp 目录。
 */
@Service
public class RestoreService {

    private final TempStorageService tempStorageService;
    private final JobCacheService jobCacheService;
    private final ModelClient modelClient;
    private final ModelProperties modelProperties;
    private final UploadProperties uploadProperties;

    public RestoreService(
            TempStorageService tempStorageService,
            JobCacheService jobCacheService,
            ModelClient modelClient,
            ModelProperties modelProperties,
            UploadProperties uploadProperties
    ) {
        this.tempStorageService = tempStorageService;
        this.jobCacheService = jobCacheService;
        this.modelClient = modelClient;
        this.modelProperties = modelProperties;
        this.uploadProperties = uploadProperties;
    }

    public RestoreResponseDto restore(MultipartFile file, boolean withScratch, boolean hr) {
        validateUpload(file);
        if (hr && !withScratch) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "高分辨率模式需要先开启划痕修复");
        }

        String jobId = tempStorageService.newJobId();
        Path jobDir;
        Path inputPath;
        try {
            jobDir = tempStorageService.ensureJobDir(jobId);
            inputPath = tempStorageService.saveInput(jobId, file);
        } catch (IOException ex) {
            throw new ResponseStatusException(HttpStatus.INTERNAL_SERVER_ERROR, "保存上传文件失败", ex);
        }

        JobMeta processing = new JobMeta(
                jobId,
                jobDir,
                inputPath,
                null,
                Instant.now(),
                JobStatus.PROCESSING,
                null
        );
        jobCacheService.put(processing);

        // Model 只认路径；须与 Java 共用同一 tmp 根目录
        ModelRestoreRequest request = new ModelRestoreRequest(
                jobId,
                inputPath.toString(),
                jobDir.toAbsolutePath().normalize().toString(),
                withScratch,
                hr,
                modelProperties.gpuId()
        );

        try {
            ModelRestoreResponse modelResponse = modelClient.restore(request);
            if (!modelResponse.success() || modelResponse.finalOutput() == null) {
                String message = modelResponse.errorMessage() != null
                        ? modelResponse.errorMessage()
                        : "修复失败";
                markFailed(jobId, processing, message);
                return failure(jobId, message);
            }

            Path restoredPath = tempStorageService.copyRestoredResult(jobId, modelResponse.finalOutput());
            JobMeta success = new JobMeta(
                    jobId,
                    jobDir,
                    inputPath,
                    restoredPath,
                    processing.createdAt(),
                    JobStatus.SUCCESS,
                    null
            );
            jobCacheService.update(jobId, success);
            return success(jobId);
        } catch (RestClientException ex) {
            String message = modelClient.extractErrorMessage(ex);
            markFailed(jobId, processing, message);
            if (message.contains("503") || message.contains("无法连接")) {
                throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, message, ex);
            }
            return failure(jobId, message);
        } catch (IOException ex) {
            String message = "读取修复结果失败: " + ex.getMessage();
            markFailed(jobId, processing, message);
            return failure(jobId, message);
        }
    }

    public Path resolveOriginal(String jobId) {
        JobMeta meta = getJobOrThrow(jobId);
        if (!Files.isRegularFile(meta.originalPath())) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "原图不存在或已过期");
        }
        return meta.originalPath();
    }

    public Path resolveRestored(String jobId) {
        JobMeta meta = getJobOrThrow(jobId);
        if (meta.status() != JobStatus.SUCCESS || meta.restoredPath() == null) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "修复图不存在或任务未完成");
        }
        if (!Files.isRegularFile(meta.restoredPath())) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "修复图不存在或已过期");
        }
        return meta.restoredPath();
    }

    private JobMeta getJobOrThrow(String jobId) {
        if (!tempStorageService.isValidJobId(jobId)) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "非法 job_id");
        }
        return jobCacheService.get(jobId)
                .filter(meta -> Files.isDirectory(meta.jobDir()))
                .orElseGet(() -> loadFromDisk(jobId));
    }

    /** 进程重启后从磁盘恢复元数据，供 TTL 未过期的 job 继续读图。 */
    private JobMeta loadFromDisk(String jobId) {
        Path jobDir = tempStorageService.jobDir(jobId);
        if (!Files.isDirectory(jobDir)) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "任务不存在或已过期");
        }
        try {
            Path original = Files.list(jobDir)
                    .filter(path -> path.getFileName().toString().startsWith("input."))
                    .findFirst()
                    .orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "原图不存在或已过期"));
            Path restored = tempStorageService.restoredPath(jobId);
            JobStatus status = Files.isRegularFile(restored) ? JobStatus.SUCCESS : JobStatus.PROCESSING;
            JobMeta meta = new JobMeta(jobId, jobDir, original, restored, Instant.now(), status, null);
            jobCacheService.put(meta);
            return meta;
        } catch (IOException ex) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND, "任务不存在或已过期", ex);
        }
    }

    private void markFailed(String jobId, JobMeta processing, String message) {
        jobCacheService.update(jobId, new JobMeta(
                jobId,
                processing.jobDir(),
                processing.originalPath(),
                null,
                processing.createdAt(),
                JobStatus.FAILED,
                message
        ));
    }

    private RestoreResponseDto success(String jobId) {
        return new RestoreResponseDto(
                jobId,
                true,
                fileUrl(jobId, "original"),
                fileUrl(jobId, "restored"),
                null
        );
    }

    private RestoreResponseDto failure(String jobId, String message) {
        return new RestoreResponseDto(
                jobId,
                false,
                fileUrl(jobId, "original"),
                null,
                message
        );
    }

    private String fileUrl(String jobId, String kind) {
        return "/api/files/" + jobId + "/" + kind;
    }

    private void validateUpload(MultipartFile file) {
        if (file == null || file.isEmpty()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "请上传图片文件");
        }
        if (file.getSize() > uploadProperties.maxSizeBytes()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "图片大小不能超过 20MB");
        }
        String contentType = file.getContentType();
        if (contentType == null) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "无法识别文件类型");
        }
        String normalized = contentType.toLowerCase(Locale.ROOT);
        if (!uploadProperties.allowedContentTypes().contains(normalized)) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "仅支持 JPG / PNG / WebP");
        }
    }
}
