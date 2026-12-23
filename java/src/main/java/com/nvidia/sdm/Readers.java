// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import com.nvidia.sdm.internal.ReadTables;
import com.nvidia.sdm.internal.jdbc.JdbcProvider;
import com.nvidia.sdm.internal.jdbc.SparkProvider;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.table.Table;

/** Read one table into owned Arrow data for either model's in-memory API. */
public final class Readers {
  private Readers() {}

  /**
   * Replace infinities with nulls in an owned, nullable floating-point vector before use.
   * Returns each changed row offset and its original signed value. NaNs and nulls are unchanged.
   */
  public static Map<Integer, Double> replaceInfinitiesInPlace(FieldVector column) {
    if (!(column instanceof Float4Vector || column instanceof Float8Vector)
        || !column.getField().isNullable()) {
      throw new IllegalArgumentException("Expected a nullable floating-point column");
    }
    Map<Integer, Double> changes = new LinkedHashMap<>();
    for (int row = 0; row < column.getValueCount(); row++) {
      if (column.isNull(row)) continue;
      double value = column instanceof Float4Vector floats
          ? floats.get(row) : ((Float8Vector) column).get(row);
      if (Double.isInfinite(value)) {
        changes.put(row, value);
        column.setNull(row);
      }
    }
    return changes;
  }

  /**
   * Read the table {@code name} through the caller's {@code connection}, which stays open. Each
   * dot-separated part is quoted as an identifier, by the quote the driver names; an unqualified
   * name is a table of the connection's current schema.
   */
  public static Table readTable(Connection connection, String name, BufferAllocator allocator)
      throws Exception {
    Objects.requireNonNull(connection, "connection");
    String quote = connection.getMetaData().getIdentifierQuoteString().trim();
    return readQuery(connection, "SELECT * FROM " + quoted(name, quote), allocator);
  }

  /** Execute caller SQL on the caller's {@code connection} without closing it. */
  public static Table readQuery(Connection connection, String sql, BufferAllocator allocator)
      throws Exception {
    Objects.requireNonNull(connection, "connection");
    Objects.requireNonNull(sql, "sql");
    JdbcProvider provider = new JdbcProvider(connection, JdbcProvider.Driver.of(connection));
    return ReadTables.collect(provider.readQuery(sql, allocator), allocator);
  }

  private static String quoted(String name, String quote) {
    Objects.requireNonNull(name, "table");
    String mark = quote.isEmpty() ? "\"" : quote;
    return java.util.Arrays.stream(name.split("\\.", -1))
        .map(part -> {
          if (part.isEmpty()) throw new IllegalArgumentException("empty table-name component");
          return mark + part.replace(mark, mark + mark) + mark;
        }).collect(java.util.stream.Collectors.joining("."));
  }

  public static Table read(Path path, BufferAllocator allocator) throws Exception {
    return read(path.toUri(), ReadOptions.builder().build(), allocator);
  }

  public static Table read(URI uri, ReadOptions options, BufferAllocator allocator)
      throws Exception {
    Objects.requireNonNull(uri, "uri");
    Objects.requireNonNull(options, "options");
    String scheme = uri.getScheme();
    boolean s3 = "s3".equalsIgnoreCase(scheme);
    if (!s3 && scheme != null && !"file".equalsIgnoreCase(scheme)) {
      throw new IllegalArgumentException("supported file schemes are file and s3");
    }
    if (!s3 && (options.profile() != null || options.accessKey() != null || options.region() != null || options.endpoint() != null)) {
      throw new IllegalArgumentException("S3 access options require an s3 URI");
    }
    String path = s3 ? uri.toString() : (scheme == null ? Path.of(uri.toString()) : Path.of(uri)).toString();
    boolean directory = path.endsWith("/") || (!s3 && Files.isDirectory(Path.of(path)));
    String lower = path.toLowerCase(java.util.Locale.ROOT);
    if (ReaderFiles.needsDecode(lower)) {
      ReadOptions.Format decodedFormat = options.format();
      if (decodedFormat == null) {
        String base = lower;
        while (base.matches(".*\\.(?:zip|tar|gz|bz2|xz)$")) base = base.substring(0, base.lastIndexOf('.'));
        if (base.endsWith(".csv") || base.endsWith(".txt")) decodedFormat = ReadOptions.Format.CSV;
        else if (base.endsWith(".parquet") || base.endsWith(".parq") || base.endsWith(".pq")) decodedFormat = ReadOptions.Format.PARQUET;
        else throw new IllegalArgumentException("unknown archive file format; provide ReadOptions.format");
      }
      Path decoded = ReaderFiles.decode(uri, options);
      Table result = null;
      try {
        ReadOptions local = ReadOptions.builder().format(decodedFormat).csvTypes(options.csvTypes())
            .csvMissingValues(options.csvMissingValues()).build();
        result = read(decoded.toUri(), local, allocator);
        Files.deleteIfExists(decoded);
        return result;
      } catch (Exception | Error failure) {
        if (result != null) {
          try { result.close(); } catch (RuntimeException closing) { failure.addSuppressed(closing); }
        }
        try { Files.deleteIfExists(decoded); } catch (java.io.IOException cleanup) { failure.addSuppressed(cleanup); }
        throw failure;
      }
    }
    ReadOptions.Format format = options.format();
    if (format == null) {
      if (lower.matches(".*\\.(?:csv|txt)(?:\\.(?:gz|zst))?")) format = ReadOptions.Format.CSV;
      else if (directory || lower.endsWith(".parquet") || lower.endsWith(".parq") || lower.endsWith(".pq")) format = ReadOptions.Format.PARQUET;
      else if (s3) {
        // A suffix-free S3 location is resolved as a dataset prefix below.
        directory = true;
        format = ReadOptions.Format.PARQUET;
      } else throw new IllegalArgumentException("unknown file format; provide ReadOptions.format");
    }
    if (format != ReadOptions.Format.CSV
        && (!options.csvTypes().isEmpty() || !options.csvMissingValues().isEmpty())) {
      throw new IllegalArgumentException("CSV column rules require CSV input");
    }
    try (Connection connection = DriverManager.getConnection("jdbc:duckdb:")) {
      if (s3) configureS3(connection, options);
      if (format == ReadOptions.Format.CSV) {
        try (Table raw = csvRows(connection, path, allocator)) {
          checkCsvHeader(connection, path, raw);
          return com.nvidia.sdm.internal.CsvTypes.infer(raw, options, allocator);
        }
      }
      String files = literal(path);
      if (directory) {
        java.util.List<String> paths = new java.util.ArrayList<>();
        try (Statement listing = connection.createStatement();
            var rows = listing.executeQuery("SELECT file FROM glob(" + literal(path.replaceAll("/+$", "") + "/**/*") + ") ORDER BY file")) {
          while (rows.next()) {
            String file = rows.getString(1);
            String relative = file.substring(Math.min(file.length(), path.replaceAll("/+$", "").length()));
            if (java.util.Arrays.stream(relative.split("/")).noneMatch(part -> part.startsWith("_") || part.startsWith("."))) paths.add(literal(file));
          }
        }
        if (paths.isEmpty()) throw new java.io.IOException("Parquet dataset contains no readable files");
        files = "[" + String.join(",", paths) + "]";
      }
      String read = "read_parquet(" + files + ", hive_partitioning=true, union_by_name=true)";
      return readQuery(connection, "SELECT * FROM " + read, allocator);
    }
  }

  private static Table csvRows(Connection connection, String path, BufferAllocator allocator) throws Exception {
    String query = "SELECT * FROM read_csv(" + literal(path)
        + ", header=true, all_varchar=true, quote='\"', null_padding=true, nullstr=''";
    try {
      return readQuery(connection, query + ")", allocator);
    } catch (java.sql.SQLException failure) {
      // DuckDB cannot pad missing fields in parallel when a quoted field spans lines.
      if (failure.getMessage() == null || !failure.getMessage().contains("null_padding in conjunction with quoted new lines")) {
        throw failure;
      }
      return readQuery(connection, query + ", parallel=false)", allocator);
    }
  }

  private static void checkCsvHeader(Connection connection, String path, Table raw) throws java.sql.SQLException {
    var fields = raw.getSchema().getFields();
    // Padding can give a field beyond the header a generated name. Check only that case.
    if (fields.isEmpty() || !fields.get(fields.size() - 1).getName().matches("column[0-9]+")) return;
    String header = "SELECT * FROM read_csv(" + literal(path)
        + ", header=false, all_varchar=true, quote='\"', null_padding=true, parallel=false, nullstr='NULL') LIMIT 1";
    try (var stmt = connection.createStatement(); var first = stmt.executeQuery(header)) {
      if (first.next() && (first.getMetaData().getColumnCount() < fields.size()
          || first.getString(fields.size()) == null)) {
        throw new IllegalArgumentException("CSV row has more fields than the header.");
      }
    }
  }

  private static void configureS3(Connection connection, ReadOptions options) throws Exception {
    StringBuilder secret = new StringBuilder("CREATE SECRET sdm_reader (TYPE s3");
    if (options.accessKey() == null) {
      secret.append(", PROVIDER credential_chain");
      if (options.profile() != null) secret.append(", PROFILE ").append(literal(options.profile()));
    } else {
      secret.append(", KEY_ID ").append(literal(options.accessKey()));
      secret.append(", SECRET ").append(literal(options.secretKey()));
      if (options.sessionToken() != null) secret.append(", SESSION_TOKEN ").append(literal(options.sessionToken()));
    }
    if (options.region() != null) secret.append(", REGION ").append(literal(options.region()));
    if (options.endpoint() != null) {
      secret.append(", ENDPOINT ").append(literal(options.endpoint().getRawAuthority()));
      secret.append(", URL_STYLE 'path', USE_SSL ").append("https".equals(options.endpoint().getScheme()));
    }
    secret.append(')');
    try (Statement statement = connection.createStatement()) {
      statement.execute(secret.toString());
    } catch (java.sql.SQLException failure) {
      // Driver errors can include the complete secret statement. Do not retain that exception.
      throw new java.sql.SQLException("S3 credential setup failed", failure.getSQLState(), failure.getErrorCode());
    }
  }

  private static String literal(String value) { return "'" + value.replace("'", "''") + "'"; }
}
