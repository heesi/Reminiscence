package com.reminiscence.web.controller;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import com.reminiscence.web.dto.HealthResponseDto;
import com.reminiscence.web.service.HealthService;

@RestController
@RequestMapping("/api")
public class HealthController {

    private final HealthService healthService;

    public HealthController(HealthService healthService) {
        this.healthService = healthService;
    }

    @GetMapping("/health")
    public HealthResponseDto health(
            @RequestParam(value = "with_scratch", defaultValue = "false") boolean withScratch,
            @RequestParam(value = "hr", defaultValue = "false") boolean hr
    ) {
        return healthService.aggregate(withScratch, hr);
    }
}
