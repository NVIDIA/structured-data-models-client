// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Select model inputs using names and metadata only, before observing any rows.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::ops::{
    ColumnPermission as Permission, InputPolicy, InputRole, InputRoles, Sensitivity,
};
use sdm_contract::{CoreError, CoreWarning, Detail, Sentence};

pub fn invalid(reason: impl Into<String>) -> CoreError {
    let reason = reason.into();
    CoreError::new(Sentence::SchemaRefinement, &reason).with_field("reason", Detail::text(reason))
}

fn excluded(reason: String) -> CoreWarning {
    CoreWarning::new(Sentence::InputExcluded, &reason).with_field("reason", Detail::text(reason))
}

fn classify(name: &str) -> Option<Sensitivity> {
    let normalized: String = name
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if [
        "apitoken",
        "apikey",
        "accesstoken",
        "refreshtoken",
        "authtoken",
        "bearertoken",
        "sessiontoken",
        "password",
        "passwordhash",
        "clientsecret",
        "apisecret",
        "secretaccesskey",
        "secretkey",
        "privatekey",
    ]
    .iter()
    .any(|suffix| normalized.ends_with(suffix))
        || normalized == "secret"
    {
        Some(Sensitivity::Secret)
    } else if (normalized.ends_with("email") && !normalized.ends_with("voicemail"))
        || normalized.ends_with("emailaddress")
        || normalized.ends_with("phonenumber")
        || normalized.ends_with("socialsecuritynumber")
        || matches!(normalized.as_str(), "ssn" | "phone")
    {
        Some(Sensitivity::Personal)
    } else {
        None
    }
}

pub fn check_tables<'a>(
    policy: &InputPolicy,
    tables: impl Iterator<Item = &'a str>,
) -> Result<(), CoreError> {
    if !policy.permissions.is_empty() {
        let known: BTreeSet<_> = tables.collect();
        if let Some(name) = policy
            .permissions
            .keys()
            .find(|k| !known.contains(k.as_str()))
        {
            return Err(invalid(format!(
                "Column permission names an unknown table '{name}'."
            )));
        }
    }
    Ok(())
}

/// Reject a sensitivity label that could be an inexact name for a selected table.
pub fn check_physical_names(
    policy: &InputPolicy,
    names: impl Iterator<Item = String>,
) -> Result<(), CoreError> {
    if policy.sensitivity.is_empty() {
        return Ok(());
    }
    let tables: BTreeSet<_> = names.collect();
    for name in policy.sensitivity.keys().filter(|n| !tables.contains(*n)) {
        if let Some(physical) = tables.iter().find(|table| {
            name.rsplit('.')
                .zip(table.rsplit('.'))
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        }) {
            return Err(invalid(format!(
                "Use the exact physical table name for '{physical}' to apply its sensitivity labels."
            )));
        }
    }
    Ok(())
}

/// None removes a whole table. Otherwise return only the excluded columns.
pub fn exclusions<'a>(
    policy: &InputPolicy,
    table: &str,
    physical: &str,
    columns: impl ExactSizeIterator<Item = &'a str> + Clone,
    mut warn: impl FnMut(CoreWarning),
) -> Result<Option<BTreeSet<String>>, CoreError> {
    let rules = policy.permissions.get(table);
    let tags = policy.sensitivity.get(physical);
    if rules.is_some() || tags.is_some() {
        let known: BTreeSet<_> = columns.clone().collect();
        for name in rules
            .into_iter()
            .flat_map(BTreeMap::keys)
            .chain(tags.into_iter().flat_map(BTreeMap::keys))
        {
            if !known.contains(name.as_str()) {
                return Err(invalid(format!(
                    "Input policy names an unknown column '{table}.{name}'."
                )));
            }
        }
    }
    let mut removed = BTreeSet::new();
    let mut unapproved = Vec::new();
    let reviewed = policy.reviewed.get(table);
    let width = columns.len();
    for name in columns {
        let decision = rules.and_then(|r| r.get(name));
        let tag = tags.and_then(|r| r.get(name));
        let detected = classify(name);
        let secret = tag == Some(&Sensitivity::Secret) || decision == Some(&Permission::Secret);
        let omitted = match decision {
            Some(rule) => *rule == Permission::Exclude,
            None => reviewed.and_then(|r| r.get(name)) == Some(&InputRole::Excluded),
        };
        if secret || (detected == Some(Sensitivity::Secret) && !omitted) {
            let hint = if secret {
                ""
            } else {
                " If only this field is sensitive, set its permission to 'exclude' to keep the remaining columns."
            };
            warn(excluded(format!(
                "Excluded table '{table}' because '{name}' may contain a secret.{hint}"
            )));
            return Ok(None);
        }
        match decision {
            Some(Permission::Key(purpose) | Permission::Feature(purpose)) => {
                if purpose.trim().is_empty() {
                    return Err(invalid(format!(
                        "Approval for '{table}.{name}' needs a purpose."
                    )));
                }
            }
            _ if omitted => {
                removed.insert(name.to_owned());
            }
            None if (tag.is_some() || detected.is_some())
                && !reviewed.is_some_and(|r| r.contains_key(name)) =>
            {
                unapproved.push(name);
            }
            _ => {}
        }
    }
    if !removed.is_empty() {
        let names = removed.iter().cloned().collect::<Vec<_>>().join(", ");
        warn(excluded(format!(
            "Excluded {names} from '{table}' as requested by the column permissions."
        )));
    }
    if !unapproved.is_empty() {
        warn(excluded(format!(
            "Excluded {} from '{table}' because personal identifiers need approval for a specific use.",
            unapproved.join(", ")
        )));
        removed.extend(unapproved.into_iter().map(str::to_owned));
    }
    if width > 0 && removed.len() == width {
        return Ok(None);
    }
    Ok(Some(removed))
}

pub fn roles(policy: &InputPolicy) -> InputRoles {
    let mut result = InputRoles::new();
    for (table, rules) in &policy.permissions {
        for (name, rule) in rules {
            let role = match rule {
                Permission::Key(_) => InputRole::Key,
                Permission::Feature(_) => InputRole::Feature,
                _ => continue,
            };
            result
                .entry(table.clone())
                .or_default()
                .insert(name.clone(), role);
        }
    }
    result
}

pub fn record_exclusions(roles: &mut InputRoles, table: &str, blocked: &BTreeSet<String>) {
    if !blocked.is_empty() {
        roles.entry(table.to_owned()).or_default().extend(
            blocked
                .iter()
                .cloned()
                .map(|name| (name, InputRole::Excluded)),
        );
    }
}

pub fn validate_roles(schema: &sdm_contract::ops::SourceDescription) -> Result<(), CoreError> {
    use sdm_contract::ops::Stype;
    let Some(state) = &schema.inference else {
        return Ok(());
    };
    let Some(approved) = &state.input_roles else {
        return Ok(());
    };
    for table in &schema.tables {
        let Some(roles) = approved.get(&table.name) else {
            continue;
        };
        for column in &table.columns {
            let Some(role) = roles.get(&column.name) else {
                continue;
            };
            if *role == InputRole::Excluded {
                return Err(invalid(format!(
                    "'{}.{}' was excluded from model inputs.",
                    table.name, column.name
                )));
            }
            let key = table.primary_key.contains(&column.name)
                || schema
                    .links
                    .iter()
                    .chain(&state.composite_links)
                    .flatten()
                    .any(|end| end.table == table.name && end.column == column.name);
            let folded = crate::fold::folds_alone(column.dtype);
            if (*role == InputRole::Key) != key || (key && column.stype != Stype::Id && !folded) {
                return Err(invalid(format!(
                    "The approved role for '{}.{}' does not match its use as a key or feature.",
                    table.name, column.name
                )));
            }
        }
    }
    Ok(())
}

/// A caller's SQL expression runs against the physical table, outside our projection.
pub fn check_calculation(
    schema: &sdm_contract::ops::HeldSchema,
    table: &str,
    name: &str,
) -> Result<(), CoreError> {
    let roles = schema
        .inference
        .as_ref()
        .and_then(|s| s.input_roles.as_deref())
        .and_then(|r| r.get(table));
    if classify(name).is_some()
        || roles.is_some_and(|r| r.values().any(|role| *role != InputRole::Feature))
    {
        return Err(invalid(format!(
            "Calculated columns on '{table}' require a view over approved inputs only. Review the output name '{name}' too."
        )));
    }
    Ok(())
}

/// Semantic views can use arbitrary expressions over the entire base table.
pub fn check_view<'a>(table: &str, names: impl Iterator<Item = &'a str>) -> Result<(), CoreError> {
    if let Some(name) = names.into_iter().find(|n| classify(n).is_some()) {
        return Err(invalid(format!(
            "'{table}.{name}' may contain sensitive data. Use a view over approved columns only."
        )));
    }
    Ok(())
}

pub fn check_required(
    spec: &sdm_contract::ops::SourceSpec,
    table: &str,
    removed: &BTreeSet<String>,
    declared: &[sdm_contract::catalog::CatalogColumn],
    keys: &[sdm_contract::catalog::CatalogKey],
) -> Result<(), CoreError> {
    use sdm_contract::catalog::KeyKind;
    let rules = spec.input_policy.permissions.get(table);
    let primary = spec.primary_keys.get(table).and_then(|g| g.value());
    let projection = spec
        .tables
        .iter()
        .find(|t| t.name == table)
        .and_then(|t| t.columns.as_ref());
    let time = spec
        .time_columns
        .get(table)
        .and_then(|g| g.value())
        .and_then(Option::as_ref);
    for name in removed.iter().chain(
        rules
            .into_iter()
            .flat_map(BTreeMap::keys)
            .filter(|n| !removed.contains(*n)),
    ) {
        let key = match primary {
            Some(pk) => pk.as_ref().is_some_and(|pk| pk.contains(name)),
            None if projection.is_some_and(|columns| !columns.contains(name)) => false,
            None => {
                declared.iter().any(|c| &c.name == name && c.primary_key)
                    || keys
                        .iter()
                        .any(|k| k.kind == KeyKind::Primary && k.columns.contains(name))
            }
        };
        let link = spec
            .relationships
            .iter()
            .flatten()
            .flatten()
            .any(|end| end.table == table && &end.column == name);
        if !removed.contains(name) {
            match rules.and_then(|r| r.get(name)) {
                Some(Permission::Key(_)) if !key && !link => {
                    return Err(invalid(format!(
                        "Declare '{table}.{name}' as a key or relationship before approving it for matching."
                    )));
                }
                Some(Permission::Feature(_)) if key || link => {
                    return Err(invalid(format!(
                        "'{table}.{name}' is a key and needs approval for matching."
                    )));
                }
                _ => continue,
            }
        }
        let unique = spec
            .unique_columns
            .get(table)
            .and_then(|g| g.value())
            .and_then(Option::as_ref)
            .is_some_and(|columns| columns.contains(name));
        if key || unique || link || time.is_some_and(|columns| columns.names().contains(name)) {
            return Err(invalid(format!(
                "'{table}.{name}' is excluded but required by a key, relationship or time column. Review the column permissions."
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_previous_exclusion_cannot_authorize_a_secret() {
        let mut policy = InputPolicy::default();
        policy
            .reviewed
            .entry("users".into())
            .or_default()
            .insert("api_token".into(), InputRole::Excluded);
        let project = |policy: &InputPolicy| {
            exclusions(
                policy,
                "users",
                "users",
                ["id", "api_token"].into_iter(),
                |_| {},
            )
            .unwrap()
        };
        assert_eq!(project(&policy), Some(BTreeSet::from(["api_token".into()])));
        policy
            .permissions
            .entry("users".into())
            .or_default()
            .insert("api_token".into(), Permission::Feature("approved".into()));
        assert_eq!(project(&policy), None);
    }

    #[test]
    fn credential_and_contact_names_are_distinct_from_metrics() {
        for name in [
            "API_TOKEN",
            "clientSecret",
            "secret_access_key",
            "API Secret",
            "password_hash",
        ] {
            assert_eq!(classify(name), Some(Sensitivity::Secret), "{name}");
        }
        for name in [
            "E-mail",
            "EmailAddress",
            "contact_email",
            "customerPhoneNumber",
        ] {
            assert_eq!(classify(name), Some(Sensitivity::Personal), "{name}");
        }
        for name in [
            "EmailCount",
            "voicemail",
            "PasswordResetCount",
            "CustomerKey",
            "token_count",
        ] {
            assert_eq!(classify(name), None, "{name}");
        }
    }
}
