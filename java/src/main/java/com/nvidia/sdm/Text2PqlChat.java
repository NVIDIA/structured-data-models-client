// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.HttpTransport;
import com.nvidia.sdm.internal.Json;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.ByteBuffer;
import java.time.DateTimeException;
import java.time.Duration;
import java.time.Instant;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionStage;
import java.util.concurrent.Flow;
import java.util.regex.Pattern;
import javax.net.ssl.SSLException;

/** One chat completion. A retry repeats the same turn without rerunning any tools. */
final class Text2PqlChat {
  private Text2PqlChat() {}

  record Reply(String content, Long tokens) {}

  private static final Duration TIMEOUT = Duration.ofSeconds(60);
  private static final Set<Integer> TEMPORARY = Set.of(408, 429, 500, 502, 503, 504);
  private static final Pattern FENCED = Pattern.compile(
      "(?isU)\\s*```(?:json)?\\s*(\\{.*\\})\\s*```\\s*");
  private static final HttpClient HTTP = HttpClient.newBuilder().connectTimeout(TIMEOUT)
      .proxy(HttpClient.Builder.NO_PROXY).followRedirects(HttpClient.Redirect.NEVER).build();

  static Reply complete(List<Map<String, String>> messages) {
    return complete(messages, System.getenv(), TIMEOUT);
  }

  static Reply complete(List<Map<String, String>> messages, Map<String, String> env, Duration timeout) {
    HttpRequest request = request(messages, env, timeout);
    try {
      for (int attempt = 0; ; attempt++) {
        String message;
        long delay = 500;
        try {
          var response = HttpTransport.exchange(HTTP, request,
              info -> new Body(info.statusCode() / 100 == 2), timeout.toNanos());
          int status = response.statusCode();
          if (status / 100 == 2) return parse(response.body());
          message = "The chat endpoint returned HTTP " + status + ". " + switch (status) {
            case 401 -> "Check your API key.";
            case 403 -> "Check your access to this model.";
            case 429 -> "The service is busy. Please retry shortly.";
            default -> TEMPORARY.contains(status)
                ? "The service is temporarily unavailable. Please retry shortly."
                : "Check the endpoint and model settings.";
          };
          if (!TEMPORARY.contains(status)) throw error(message);
          delay = response.headers().firstValue("Retry-After").map(Text2PqlChat::delay).orElse(500L);
        } catch (SSLException failure) {
          throw error("Could not connect to the chat endpoint. Check its configuration.");
        } catch (HttpTimeoutException failure) {
          message = "The chat request timed out. Please try again.";
        } catch (IOException failure) {
          message = "Could not connect to the chat endpoint. Please try again.";
        }
        if (attempt > 0 || delay > 5000) throw error(message);
        Thread.sleep(delay);
      }
    } catch (InterruptedException failure) {
      Thread.currentThread().interrupt();
      throw error("The chat request was interrupted.");
    }
  }

  private static HttpRequest request(List<Map<String, String>> messages, Map<String, String> env,
      Duration timeout) {
    String model = env.getOrDefault("SDM_LLM_MODEL", "");
    String key = env.getOrDefault("SDM_LLM_API_KEY", "");
    try {
      URI uri = URI.create(env.getOrDefault("SDM_LLM_ENDPOINT", ""));
      boolean local = "http".equalsIgnoreCase(uri.getScheme()) && uri.getHost() != null
          && Set.of("localhost", "127.0.0.1", "[::1]").contains(uri.getHost().toLowerCase(Locale.ROOT));
      if (!(local || "https".equalsIgnoreCase(uri.getScheme())) || uri.getHost() == null
          || uri.getRawUserInfo() != null || uri.getRawQuery() != null || uri.getRawFragment() != null
          || uri.getPort() == 0 || uri.getPort() > 65535 || model.isBlank()
          || key.chars().anyMatch(c -> c < 32 || c > 126)) throw new IllegalArgumentException();
      var payload = Json.write(Map.of("model", model, "messages", messages, "temperature", 0,
          "max_tokens", 1536, "response_format", Map.of("type", "json_object")));
      var request = HttpRequest.newBuilder(uri).timeout(timeout).header("Content-Type", "application/json")
          .POST(HttpRequest.BodyPublishers.ofByteArray(payload));
      if (!key.isEmpty()) request.header("Authorization", "Bearer " + key);
      return request.build();
    } catch (IllegalArgumentException | Json.JsonException failure) {
      // URI, header and JSON exceptions can all quote private inputs.
      throw new StructuredDataException("Set SDM_LLM_ENDPOINT to an HTTPS chat completions URL or localhost, "
          + "SDM_LLM_MODEL and optionally SDM_LLM_API_KEY.", "INVALID_CONFIGURATION", Map.of(), null);
    }
  }

  private static StructuredDataException error(String message) {
    return new StructuredDataException(message, "TRANSPORT_ERROR", Map.of(), null);
  }

  /** Retry-After can be a count of seconds or an HTTP date. Never shorten a long requested wait. */
  private static long delay(String after) {
    String text = after.strip();
    if (text.matches("[0-9]+")) {
      try { return Math.multiplyExact(Long.parseLong(text), 1000L); }
      catch (ArithmeticException | NumberFormatException tooLong) { return Long.MAX_VALUE; }
    }
    try {
      Instant when = ZonedDateTime.parse(text, DateTimeFormatter.RFC_1123_DATE_TIME).toInstant();
      return Math.max(0, Duration.between(Instant.now(), when).toMillis());
    } catch (DateTimeException failure) {
      return 500;
    }
  }

  private static Reply parse(byte[] body) {
    try {
      if (Json.read(body) instanceof Map<?, ?> data
          && (data.get("usage") == null || data.get("usage") instanceof Map<?, ?>)
          && data.get("choices") instanceof List<?> choices && !choices.isEmpty()
          && choices.get(0) instanceof Map<?, ?> choice && choice.get("message") instanceof Map<?, ?> message
          && message.get("content") instanceof String text && text.codePointCount(0, text.length()) <= 8192) {
        var block = FENCED.matcher(text);
        Long tokens = data.get("usage") instanceof Map<?, ?> usage
            && usage.get("total_tokens") instanceof Long count && count >= 0 ? count : null;
        return new Reply(block.matches() ? block.group(1) : text, tokens);
      }
    } catch (Json.JsonException failure) {
      // Report the same error for a malformed envelope and invalid JSON.
    }
    throw error("The chat endpoint returned an invalid response. Check the model settings.");
  }

  /** Stop the stream at the byte cap, even without Content-Length. Discard HTTP error bodies. */
  private static final class Body implements HttpResponse.BodySubscriber<byte[]> {
    private final CompletableFuture<byte[]> result = new CompletableFuture<>();
    private final ByteBuffer buffer;
    private Flow.Subscription subscription;

    Body(boolean success) { buffer = ByteBuffer.allocate(success ? 65536 : 0); }
    @Override public CompletionStage<byte[]> getBody() { return result; }
    @Override public void onSubscribe(Flow.Subscription source) {
      subscription = source;
      if (buffer.hasRemaining()) source.request(Long.MAX_VALUE);
      else stop();
    }
    @Override public void onNext(List<ByteBuffer> chunks) {
      for (var chunk : chunks) {
        if (chunk.remaining() > buffer.remaining()) {
          stop();
          return;
        }
        buffer.put(chunk);
      }
    }
    private void stop() {
      result.complete(new byte[0]);
      subscription.cancel();
    }
    @Override public void onComplete() {
      result.complete(Arrays.copyOf(buffer.array(), buffer.position()));
    }
    @Override public void onError(Throwable failure) { result.completeExceptionally(failure); }
  }
}
