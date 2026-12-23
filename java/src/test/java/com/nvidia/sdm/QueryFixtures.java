// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.sdm;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.table.Table;

final class QueryFixtures {
  private QueryFixtures() {}

  static final List<Relationship> LINKS = List.of(
      new Relationship("sales", "customer_id", "customers", "customer_id"),
      new Relationship("sales", "promotion_id", "promotions", "promotion_id"));
  /** The bridge's links, beside {@link #LINKS}: with them, sales reach promotions by two routes. */
  static final List<Relationship> BRIDGE_LINKS = List.of(
      new Relationship("sale_promotions", "sale_id", "sales", "sale_id"),
      new Relationship("sale_promotions", "promotion_id", "promotions", "promotion_id"));

  /** The shop in DuckDB, with the bridge of the promotions each sale had where {@code bridge}. */
  static Connection shop(boolean bridge) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    String day = "TIMESTAMP '2024-03-01' + INTERVAL (%d) DAY";
    try (Statement sql = connection.createStatement()) {
      sql.execute("CREATE TABLE customers AS SELECT * FROM (VALUES (1::BIGINT, 'F'), (2, 'M'), (3, 'F')) "
          + "t(customer_id, gender)");
      sql.execute("CREATE TABLE promotions AS SELECT * FROM (VALUES (1::BIGINT, 'spring'), (2, 'summer')) "
          + "t(promotion_id, name)");
      sql.execute("CREATE TABLE sales (sale_id BIGINT, customer_id BIGINT, promotion_id BIGINT, amount DOUBLE, "
          + "sold_at TIMESTAMP)");
      sql.execute("INSERT INTO sales VALUES (1, 1, 1, 10.0, " + day.formatted(-100) + "), (2, 2, 2, 20.0, "
          + day.formatted(-20) + "), (3, 3, 1, 40.0, " + day.formatted(-10) + "), (4, 1, NULL, 80.0, "
          + day.formatted(-5) + "), (5, 3, 1, 160.0, " + day.formatted(10) + ")");
      if (bridge) sql.execute("CREATE TABLE sale_promotions AS SELECT * FROM (VALUES (1::BIGINT, 1::BIGINT, "
          + "1::BIGINT), (2, 1, 2), (3, 2, 2), (4, 3, 1), (5, 3, 2), (6, 3, 1), (7, 5, 1)) t(link_id, sale_id, promotion_id)");
    }
    return connection;
  }

  /** The shop's schema on {@code route}: keyed, linked, the sales dated by sold_at, nothing else dated. */
  static Schema described(String route, Connection connection, boolean bridge) throws Exception {
    List<String> names = new ArrayList<>(List.of("customers", "promotions", "sales"));
    List<Relationship> links = new ArrayList<>(LINKS);
    if (bridge) {
      names.add("sale_promotions");
      links.addAll(BRIDGE_LINKS);
    }
    if (route.equals("duckdb")) {
      FromSourceOptions.Builder options = FromSourceOptions.builder().primaryKey("customers", "customer_id")
          .primaryKey("promotions", "promotion_id").primaryKey("sales", "sale_id")
          .noTimeColumn("customers").noTimeColumn("promotions").timeColumn("sales", "sold_at").relationships(links);
      if (bridge) options.primaryKey("sale_promotions", "link_id").noTimeColumn("sale_promotions");
      return Schema.fromSource(DuckDbSource.of(connection), options.build());
    }
    try (RootAllocator allocator = new RootAllocator()) {
      Map<String, Table> tables = new LinkedHashMap<>();
      try {
        for (String name : names) tables.put(name, Readers.readTable(connection, name, allocator));
        Schema schema = Schema.fromData(tables).withPrimaryKey("customers", "customer_id")
            .withPrimaryKey("promotions", "promotion_id").withPrimaryKey("sales", "sale_id");
        if (bridge) schema = schema.withPrimaryKey("sale_promotions", "link_id");
        return schema.withTimeColumn("sales", "sold_at").withRelationships(links);
      } finally {
        tables.values().forEach(Table::close);
      }
    }
  }

  /** 600 budgets, store Si holding target i in months 0 and 1, then budget (S0, 0) again with {@code target}. */
  static Connection budgets(double target) throws Exception {
    Connection connection = DriverManager.getConnection("jdbc:duckdb:");
    try (var sql = connection.createStatement()) {
      sql.execute("CREATE TABLE Budget AS SELECT 'S' || i StoreKey, m::BIGINT \"Month\", i::DOUBLE Target "
          + "FROM range(300) t(i) CROSS JOIN range(2) s(m) ORDER BY i, m");
      sql.execute("INSERT INTO Budget VALUES ('S0', 0, " + target + ")");
    }
    return connection;
  }
}
