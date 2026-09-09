package com.reminiscence.web.dto;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonProperty;

public record ModelHealthResponse(
        String status,
        String version,
        @JsonProperty("cuda_available") boolean cudaAvailable,
        @JsonProperty("cuda_device_count") int cudaDeviceCount,
        @JsonProperty("dlib_predictor_exists") boolean dlibPredictorExists,
        @JsonProperty("dlib_predictor_path") String dlibPredictorPath,
        @JsonProperty("checkpoint_root") String checkpointRoot,
        @JsonProperty("missing_checkpoints") List<ModelCheckpointStatus> missingCheckpoints
) {
    public record ModelCheckpointStatus(
            String path,
            boolean exists,
            String description
    ) {
    }
}
