package com.reminiscence.web.service;

import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestClientResponseException;

import com.reminiscence.web.config.ModelProperties;
import com.reminiscence.web.dto.ModelHealthResponse;
import com.reminiscence.web.dto.ModelRestoreRequest;
import com.reminiscence.web.dto.ModelRestoreResponse;

/** 对 Model 服务 /v1/* 的 HTTP 封装；超时由 RestClientConfig 的 read-timeout 控制。 */
@Service
public class ModelClient {

    private final RestClient restClient;
    private final ModelProperties modelProperties;

    public ModelClient(RestClient modelRestClient, ModelProperties modelProperties) {
        this.restClient = modelRestClient;
        this.modelProperties = modelProperties;
    }

    public ModelHealthResponse fetchHealth(boolean withScratch, boolean hr) {
        return restClient.get()
                .uri(uriBuilder -> uriBuilder
                        .path("/v1/health")
                        .queryParam("with_scratch", withScratch)
                        .queryParam("hr", hr)
                        .build())
                .retrieve()
                .body(ModelHealthResponse.class);
    }

    public ModelRestoreResponse restore(ModelRestoreRequest request) {
        return restClient.post()
                .uri("/v1/restore")
                .body(request)
                .retrieve()
                .body(ModelRestoreResponse.class);
    }

    public boolean isReachable() {
        try {
            fetchHealth(false, false);
            return true;
        } catch (RestClientException ex) {
            return false;
        }
    }

    public String extractErrorMessage(Exception ex) {
        if (ex instanceof RestClientResponseException responseEx) {
            return "Model 服务错误 (" + responseEx.getStatusCode().value() + "): "
                    + responseEx.getResponseBodyAsString();
        }
        return "无法连接 Model 服务 (" + modelProperties.baseUrl() + "): " + ex.getMessage();
    }
}
