package com.reminiscence.web.config;

import java.time.Duration;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.web.client.RestClient;

@Configuration
public class RestClientConfig {

    @Bean
    RestClient modelRestClient(ModelProperties modelProperties) {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout((int) modelProperties.connectTimeout().toMillis());
        factory.setReadTimeout((int) modelProperties.readTimeout().toMillis());

        return RestClient.builder()
                .baseUrl(modelProperties.baseUrl())
                .requestFactory(factory)
                .build();
    }
}
