// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import static org.junit.jupiter.api.Assertions.*;

import com.nvidia.sdm.internal.Json;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class Text2PqlChatTest {
  private static final List<Map<String, String>> MESSAGES = List.of(
      Map.of("role", "system", "content", "Return one JSON object."),
      Map.of("role", "user", "content", "private input"));
  private static final Duration TIMEOUT = Duration.ofSeconds(5);

  private static Map<String, String> config(String url) {
    return Map.of("SDM_LLM_ENDPOINT", url, "SDM_LLM_MODEL", "test", "SDM_LLM_API_KEY", "private-key");
  }

  private static String response(String content, long tokens) throws Json.JsonException {
    return new String(Json.write(Map.of("choices", List.of(Map.of("message", Map.of("content", content))),
        "usage", Map.of("total_tokens", tokens))), StandardCharsets.UTF_8);
  }

  private record Reply(int status, String body, String delay) {}

  /** A local chat endpoint, recording exactly what was sent on each attempt. */
  private static final class Endpoint implements AutoCloseable {
    final HttpServer server;
    final List<String> bodies = Collections.synchronizedList(new ArrayList<>());
    final List<String> auth = Collections.synchronizedList(new ArrayList<>());
    final CountDownLatch finish = new CountDownLatch(1);

    Endpoint(Reply... script) throws IOException {
      server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
      server.createContext("/", exchange -> {
        try (exchange) {
          var reply = script[Math.min(bodies.size(), script.length - 1)];
          auth.add(exchange.getRequestHeaders().getFirst("Authorization"));
          bodies.add(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
          if (reply.delay() != null) exchange.getResponseHeaders().add("Retry-After", reply.delay());
          if (reply.status() == 307) exchange.getResponseHeaders().add("Location", "/other");
          exchange.sendResponseHeaders(reply.status(), 0);
          if (reply.body() == null) {
            try { finish.await(3, TimeUnit.SECONDS); }
            catch (InterruptedException e) { Thread.currentThread().interrupt(); }
          } else {
            exchange.getResponseBody().write(reply.body().getBytes(StandardCharsets.UTF_8));
          }
        }
      });
      server.start();
    }

    String url() { return "http://127.0.0.1:" + server.getAddress().getPort() + "/v1/chat/completions"; }
    Text2PqlChat.Reply ask() { return Text2PqlChat.complete(MESSAGES, config(url()), TIMEOUT); }
    @Override public void close() { finish.countDown(); server.stop(0); }
  }

  @ParameterizedTest @ValueSource(ints = {408, 429, 500, 502, 503, 504})
  void retriesOnlyThisRequestOnceAndUnwrapsASingleJsonBlock(int status) throws Exception {
    String json = "{\"action\":\"clarify\"}";
    String content = "  ```JSON\n" + json + "\n```\n";
    try (var endpoint = new Endpoint(new Reply(status, "private diagnostic", "0"),
        new Reply(200, response(content, 24), null))) {
      assertEquals(new Text2PqlChat.Reply(json, 24L), endpoint.ask());
      assertEquals(List.of("Bearer private-key", "Bearer private-key"), endpoint.auth);
      assertEquals(2, endpoint.bodies.size());
      assertEquals(endpoint.bodies.get(0), endpoint.bodies.get(1));
      assertEquals(Map.of("messages", MESSAGES, "model", "test", "temperature", 0L,
          "max_tokens", 1536L, "response_format", Map.of("type", "json_object")),
          Json.read(endpoint.bodies.get(0).getBytes(StandardCharsets.UTF_8)));
    }
  }

  @Test void leavesProseForTheActionValidatorAndOmitsMissingCredentials() throws Exception {
    var content = "prefix ```json\n{}\n```";
    try (var endpoint = new Endpoint(new Reply(200, response(content, -1), null))) {
      var env = Map.of("SDM_LLM_ENDPOINT", endpoint.url(), "SDM_LLM_MODEL", "test");
      assertEquals(new Text2PqlChat.Reply(content, null), Text2PqlChat.complete(MESSAGES, env, TIMEOUT));
      assertNull(endpoint.auth.get(0));
    }
  }

  @Test void unsafeSettingsNeverReachTheServer() throws Exception {
    try (var endpoint = new Endpoint(new Reply(200, response("{}", 1), null))) {
      String url = endpoint.url();
      for (var env : List.of(config("http://example.invalid/chat"), config("https://127.0.0.1:0"),
          config("https://127.0.0.1:70000"), config(url + "?private-key"), config(url + "#private-key"),
          config(url.replace("//", "//private-key@")), config("https://[invalid"),
          Map.of("SDM_LLM_ENDPOINT", url, "SDM_LLM_MODEL", " "),
          Map.of("SDM_LLM_ENDPOINT", url, "SDM_LLM_MODEL", "test", "SDM_LLM_API_KEY", "a\nprivate-key"))) {
        var error = assertThrows(StructuredDataException.class,
            () -> Text2PqlChat.complete(MESSAGES, env, TIMEOUT));
        assertEquals("INVALID_CONFIGURATION", error.code());
        assertFalse(error.toString().contains("private-key"));
        assertNull(error.getCause());
      }
      assertTrue(endpoint.bodies.isEmpty());
    }
  }

  @Test void redirectsRefusalsAndLongOrRepeatedThrottlingAreSafe() throws Exception {
    for (var reply : List.of(new Reply(307, "private", null), new Reply(401, "private", null),
        new Reply(403, "private", null), new Reply(429, "private", "6"), new Reply(429, "private", "0"),
        new Reply(503, "private", "Fri, 01 Jan 2100 00:00:00 GMT"))) {
      try (var endpoint = new Endpoint(reply)) {
        var error = assertThrows(StructuredDataException.class, endpoint::ask);
        assertEquals("TRANSPORT_ERROR", error.code());
        assertTrue(error.getMessage().contains("HTTP " + reply.status()));
        assertFalse(error.toString().contains("private"));
        assertNull(error.getCause());
        assertEquals("0".equals(reply.delay()) ? 2 : 1, endpoint.bodies.size());
      }
    }
  }

  @Test void boundsBothStreamBytesAndDecodedCharacters() throws Exception {
    String valid = response("😀".repeat(8192), 0);
    String padded = valid + " ".repeat(65536 - valid.getBytes(StandardCharsets.UTF_8).length);
    try (var endpoint = new Endpoint(new Reply(200, padded, null))) {
      assertEquals(new Text2PqlChat.Reply("😀".repeat(8192), 0L), endpoint.ask());
    }
    for (String invalid : List.of(padded + " ", response("x".repeat(8193), 2), "private", "{}",
        "{\"choices\":[{\"message\":{\"content\":\"ok\"}}],\"usage\":\"private\"}",
        "{\"choices\":[{\"message\":{\"content\":123}}]}")) {
      try (var endpoint = new Endpoint(new Reply(200, invalid, null))) {
        var error = assertThrows(StructuredDataException.class, endpoint::ask);
        assertEquals("TRANSPORT_ERROR", error.code());
        assertTrue(error.getMessage().contains("invalid response"));
        assertNull(error.getCause());
        assertEquals(1, endpoint.bodies.size());
      }
    }
  }

  @Test void timeoutIncludesTheWholeResponseBody() throws Exception {
    try (var endpoint = new Endpoint(new Reply(200, null, null))) {
      var error = assertThrows(StructuredDataException.class, () ->
          Text2PqlChat.complete(MESSAGES, config(endpoint.url()), Duration.ofMillis(150)));
      assertEquals("TRANSPORT_ERROR", error.code());
      assertTrue(error.getMessage().contains("timed out"));
    }
  }
}
