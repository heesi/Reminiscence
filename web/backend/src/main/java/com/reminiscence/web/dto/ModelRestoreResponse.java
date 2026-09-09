package com.reminiscence.web.dto;

import java.util.Map;

import com.fasterxml.jackson.annotation.JsonProperty;

public record ModelRestoreResponse(
        @JsonProperty("job_id") String jobId,
        boolean success,
        @JsonProperty("final_output") String finalOutput,
        @JsonProperty("stage_outputs") Map<String, String> stageOutputs,
        @JsonProperty("error_message") String errorMessage
) {
}
