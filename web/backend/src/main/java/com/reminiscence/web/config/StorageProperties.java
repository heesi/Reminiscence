package com.reminiscence.web.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "reminiscence.storage")
public record StorageProperties(
        String tmpDir,
        int ttlHours
) {
}
