package com.reminiscence.web.dto;

import java.util.List;

public record HealthResponseDto(
        String status,
        String backend,
        ModelHealthDto model
) {
    public record ModelHealthDto(
            String status,
            boolean reachable,
            String version,
            boolean cudaAvailable,
            int cudaDeviceCount,
            boolean dlibPredictorExists,
            String checkpointRoot,
            List<MissingCheckpointDto> missingCheckpoints,
            String errorMessage
    ) {
    }

    public record MissingCheckpointDto(
            String path,
            boolean exists,
            String description
    ) {
    }
}
