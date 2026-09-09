package com.reminiscence.web.controller;

import java.nio.file.Files;
import java.nio.file.Path;

import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import com.reminiscence.web.service.RestoreService;

/** 按 job_id 读原图 / 修复图；不提供目录列表。 */
@RestController
@RequestMapping("/api/files")
public class FileController {

    private final RestoreService restoreService;

    public FileController(RestoreService restoreService) {
        this.restoreService = restoreService;
    }

    @GetMapping("/{jobId}/original")
    public ResponseEntity<Resource> original(@PathVariable String jobId) {
        Path path = restoreService.resolveOriginal(jobId);
        return fileResponse(path, "original" + extension(path), false);
    }

    @GetMapping("/{jobId}/restored")
    public ResponseEntity<Resource> restored(
            @PathVariable String jobId,
            @RequestParam(value = "download", defaultValue = "false") boolean download
    ) {
        Path path = restoreService.resolveRestored(jobId);
        String filename = "restored" + extension(path);
        return fileResponse(path, filename, download);
    }

    private ResponseEntity<Resource> fileResponse(Path path, String filename, boolean download) {
        if (!Files.isRegularFile(path)) {
            return ResponseEntity.notFound().build();
        }
        Resource resource = new FileSystemResource(path);
        MediaType mediaType = probeMediaType(path);
        ResponseEntity.BodyBuilder builder = ResponseEntity.ok().contentType(mediaType);
        if (download) {
            builder.header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=\"" + filename + "\"");
        }
        return builder.body(resource);
    }

    private MediaType probeMediaType(Path path) {
        try {
            String probed = Files.probeContentType(path);
            if (probed != null) {
                return MediaType.parseMediaType(probed);
            }
        } catch (Exception ignored) {
            // fall through
        }
        return MediaType.APPLICATION_OCTET_STREAM;
    }

    private String extension(Path path) {
        String name = path.getFileName().toString();
        int dot = name.lastIndexOf('.');
        return dot >= 0 ? name.substring(dot) : ".jpg";
    }
}
