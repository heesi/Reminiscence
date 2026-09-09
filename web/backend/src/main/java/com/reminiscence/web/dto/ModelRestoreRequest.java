package com.reminiscence.web.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

public record ModelRestoreRequest(
        @JsonProperty("job_id") String jobId,
        @JsonProperty("input_path") String inputPath,
        @JsonProperty("work_dir") String workDir,
        @JsonProperty("with_scratch") boolean withScratch,
        @JsonProperty("hr") boolean hr,
        @JsonProperty("gpu_id") String gpuId
) {
}
