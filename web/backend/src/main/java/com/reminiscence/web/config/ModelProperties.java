package com.reminiscence.web.config;

import java.time.Duration;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "reminiscence.model")
public record ModelProperties(
        String baseUrl,
        Duration connectTimeout,
        Duration readTimeout,
        String gpuId
) {
}
