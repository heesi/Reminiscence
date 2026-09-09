package com.reminiscence.web.controller;

import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import com.reminiscence.web.dto.RestoreResponseDto;
import com.reminiscence.web.service.RestoreService;

/** 前端唯一写操作：上传并同步等待 Model 修完。 */
@RestController
@RequestMapping("/api")
public class RestoreController {

    private final RestoreService restoreService;

    public RestoreController(RestoreService restoreService) {
        this.restoreService = restoreService;
    }

    @PostMapping(value = "/restore", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public RestoreResponseDto restore(
            @RequestParam("file") MultipartFile file,
            @RequestParam(value = "with_scratch", defaultValue = "false") boolean withScratch,
            @RequestParam(value = "hr", defaultValue = "false") boolean hr
    ) {
        return restoreService.restore(file, withScratch, hr);
    }
}
