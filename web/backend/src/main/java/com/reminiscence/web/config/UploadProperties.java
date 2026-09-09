package com.reminiscence.web.config;

import java.util.List;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "reminiscence.upload")
public record UploadProperties(
        long maxSizeBytes,
        List<String> allowedContentTypes
) {
}
