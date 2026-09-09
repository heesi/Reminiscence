package com.reminiscence.web.service;

import java.util.List;

import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClientException;

import com.reminiscence.web.dto.HealthResponseDto;
import com.reminiscence.web.dto.HealthResponseDto.ModelHealthDto;
import com.reminiscence.web.dto.HealthResponseDto.MissingCheckpointDto;
import com.reminiscence.web.dto.ModelHealthResponse;

/**
 * 聚合 Web 自身状态与 Model /v1/health。
 * Model 不可达时 overall=degraded，不把 HTTP 异常直接抛给前端。
 */
@Service
public class HealthService {

    private final ModelClient modelClient;

    public HealthService(ModelClient modelClient) {
        this.modelClient = modelClient;
    }

    public HealthResponseDto aggregate(boolean withScratch, boolean hr) {
        try {
            ModelHealthResponse model = modelClient.fetchHealth(withScratch, hr);
            List<MissingCheckpointDto> missing = model.missingCheckpoints() == null
                    ? List.of()
                    : model.missingCheckpoints().stream()
                            .map(item -> new MissingCheckpointDto(item.path(), item.exists(), item.description()))
                            .toList();

            ModelHealthDto modelDto = new ModelHealthDto(
                    model.status(),
                    true,
                    model.version(),
                    model.cudaAvailable(),
                    model.cudaDeviceCount(),
                    model.dlibPredictorExists(),
                    model.checkpointRoot(),
                    missing,
                    null
            );

            String overall = resolveOverallStatus(model.status());
            return new HealthResponseDto(overall, "ok", modelDto);
        } catch (RestClientException ex) {
            ModelHealthDto modelDto = new ModelHealthDto(
                    "unreachable",
                    false,
                    null,
                    false,
                    0,
                    false,
                    null,
                    List.of(),
                    modelClient.extractErrorMessage(ex)
            );
            return new HealthResponseDto("degraded", "ok", modelDto);
        }
    }

    private String resolveOverallStatus(String modelStatus) {
        if ("ok".equals(modelStatus)) {
            return "ok";
        }
        if ("degraded".equals(modelStatus)) {
            return "degraded";
        }
        return "fail";
    }
}
