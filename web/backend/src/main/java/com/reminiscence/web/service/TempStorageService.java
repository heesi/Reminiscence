package com.reminiscence.web.service;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.util.Comparator;
import java.util.Locale;
import java.util.UUID;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import com.reminiscence.web.config.StorageProperties;

/**
 * tmp/{job_id}/ 下的输入图与 Model 产物。
 * job_id 仅接受 UUID，防路径穿越。
 */
@Service
public class TempStorageService {

    private static final Pattern JOB_ID_PATTERN = Pattern.compile(
            "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
    );

    private static final String INPUT_BASENAME = "input";
    private static final String RESTORED_BASENAME = "restored";

    private final Path tmpRoot;
    private final int ttlHours;

    public TempStorageService(StorageProperties storageProperties) throws IOException {
        this.tmpRoot = Path.of(storageProperties.tmpDir()).toAbsolutePath().normalize();
        this.ttlHours = storageProperties.ttlHours();
        Files.createDirectories(tmpRoot);
    }

    public String newJobId() {
        return UUID.randomUUID().toString();
    }

    public boolean isValidJobId(String jobId) {
        return jobId != null && JOB_ID_PATTERN.matcher(jobId).matches();
    }

    public Path jobDir(String jobId) {
        validateJobId(jobId);
        Path dir = tmpRoot.resolve(jobId).normalize();
        if (!dir.startsWith(tmpRoot)) {
            throw new IllegalArgumentException("非法 job_id");
        }
        return dir;
    }

    public Path ensureJobDir(String jobId) throws IOException {
        Path dir = jobDir(jobId);
        Files.createDirectories(dir);
        return dir;
    }

    public Path saveInput(String jobId, MultipartFile file) throws IOException {
        Path dir = ensureJobDir(jobId);
        String ext = extensionFromFilename(file.getOriginalFilename());
        Path input = dir.resolve(INPUT_BASENAME + ext);
        file.transferTo(input);
        return input.toAbsolutePath().normalize();
    }

    public Path restoredPath(String jobId) {
        Path dir = jobDir(jobId);
        try (Stream<Path> files = Files.list(dir)) {
            return files
                    .filter(path -> {
                        String name = path.getFileName().toString().toLowerCase(Locale.ROOT);
                        return name.startsWith(RESTORED_BASENAME + ".");
                    })
                    .findFirst()
                    .orElse(dir.resolve(RESTORED_BASENAME + ".jpg"));
        } catch (IOException ex) {
            return dir.resolve(RESTORED_BASENAME + ".jpg");
        }
    }

    /** Model 的 final_output 可能是文件或目录，统一复制为 restored.* */
    public Path copyRestoredResult(String jobId, String finalOutput) throws IOException {
        Path target = restoredPath(jobId);
        Path source = Path.of(finalOutput).toAbsolutePath().normalize();

        if (Files.isDirectory(source)) {
            try (Stream<Path> files = Files.walk(source)) {
                source = files
                        .filter(Files::isRegularFile)
                        .filter(this::isImageFile)
                        .sorted(Comparator.comparing(Path::toString))
                        .findFirst()
                        .orElseThrow(() -> new IOException("修复结果目录为空: " + finalOutput));
            }
        }

        if (!Files.isRegularFile(source)) {
            throw new IOException("修复结果不存在: " + finalOutput);
        }

        String ext = extensionFromFilename(source.getFileName().toString());
        Path resolvedTarget = jobDir(jobId).resolve(RESTORED_BASENAME + ext);
        Files.copy(source, resolvedTarget, StandardCopyOption.REPLACE_EXISTING);
        return resolvedTarget.toAbsolutePath().normalize();
    }

    public void deleteJob(String jobId) throws IOException {
        if (!isValidJobId(jobId)) {
            return;
        }
        Path dir = jobDir(jobId);
        if (!Files.exists(dir)) {
            return;
        }
        try (Stream<Path> walk = Files.walk(dir)) {
            walk.sorted(Comparator.reverseOrder()).forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException ignored) {
                    // best effort
                }
            });
        }
    }

    public int cleanupExpired() throws IOException {
        if (!Files.isDirectory(tmpRoot)) {
            return 0;
        }
        Instant cutoff = Instant.now().minusSeconds((long) ttlHours * 3600);
        int removed = 0;
        try (Stream<Path> dirs = Files.list(tmpRoot)) {
            for (Path dir : dirs.toList()) {
                if (!Files.isDirectory(dir)) {
                    continue;
                }
                String name = dir.getFileName().toString();
                if (!isValidJobId(name)) {
                    continue;
                }
                Instant lastModified = Files.getLastModifiedTime(dir).toInstant();
                if (lastModified.isBefore(cutoff)) {
                    deleteJob(name);
                    removed++;
                }
            }
        }
        return removed;
    }

    public Path tmpRoot() {
        return tmpRoot;
    }

    private void validateJobId(String jobId) {
        if (!isValidJobId(jobId)) {
            throw new IllegalArgumentException("非法 job_id");
        }
    }

    private boolean isImageFile(Path path) {
        String name = path.getFileName().toString().toLowerCase(Locale.ROOT);
        return name.endsWith(".jpg") || name.endsWith(".jpeg")
                || name.endsWith(".png") || name.endsWith(".webp");
    }

    private String extensionFromFilename(String filename) {
        if (filename == null || !filename.contains(".")) {
            return ".jpg";
        }
        String ext = filename.substring(filename.lastIndexOf('.')).toLowerCase(Locale.ROOT);
        if (!ext.matches("\\.(jpg|jpeg|png|webp)")) {
            return ".jpg";
        }
        return ext.equals(".jpeg") ? ".jpg" : ext;
    }
}
