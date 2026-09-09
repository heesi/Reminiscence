package com.reminiscence.web.dto;

public record RestoreResponseDto(
        String jobId,
        boolean success,
        String originalUrl,
        String restoredUrl,
        String errorMessage
) {
}
