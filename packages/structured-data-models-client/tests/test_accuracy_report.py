# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`accuracy_report` holds back rows whose answer is known, hides their
answers from the model, predicts them and compares.

The model is a scripted endpoint; each expected score is counted by hand
from its answer and from the shop's rows.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest
from customer_journeys import described, purchases

from sdm_client import (
    KumoRelational,
    KumoTabular,
    PredictiveQuery,
    Schema,
    SDMClient,
    SDMWarning,
    StructuredDataError,
)

URL = 'http://localhost'
PREFERENCE = 'PREDICT Customers.Preference FOR EACH Customers.CustomerKey'
SPENT = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'
SPENT_OVER_200 = (
    'PREDICT SUM(Sales.Amount, 0, 30, days) > 200 '
    'FOR EACH Customers.CustomerKey'
)
#: The shop's last sale is on 2024-05-30, so the latest window of 30 days
#: that is complete starts on 2024-04-30.
LATEST = pd.Timestamp('2024-04-30')


class Endpoint:
    """The scripted model: each predicted row gets `answer(payload)`; every
    payload it is sent is kept."""

    def __init__(
        self,
        requests_mock: Any,
        answer: Callable[[dict[str, Any]], Any],
        key: str = 'instance_id',
    ) -> None:
        self.payloads: list[dict[str, Any]] = []
        self._answer = answer
        self._key = key
        requests_mock.post(f'{URL}/v1/predictions', json=self._respond)

    def _respond(self, posted: Any, _context: Any) -> dict[str, Any]:
        payload = posted.json()
        self.payloads.append(payload)
        table = payload['predict']['instance_table']
        at = table['columns'].index(self._key)
        return {
            'object': 'prediction.response',
            'id': 'scripted',
            'model': 'scripted',
            'metadata': {},
            'predictions': [
                {
                    'id': str(row[at]),
                    'row_index': index,
                    'prediction': self._answer(payload),
                }
                for index, row in enumerate(table['rows'])
            ],
        }


def preference(customer: Any) -> str:
    """Customer `k`'s preference in the shop: 'a', 'b' or 'c' by `k % 3`."""
    return 'abc'[int(customer) % 3]


def spent(anchor: pd.Timestamp) -> dict[int, float]:
    """Each customer's spend in the 30 days after `anchor`, from the shop's
    rows."""
    sales = purchases()['Sales'].dropna(subset=['CustomerKey'])
    window = sales[
        (sales.PurchasedAt > anchor)
        & (sales.PurchasedAt <= anchor + pd.Timedelta(days=30))
    ]
    total = window.groupby('CustomerKey').Amount.sum()
    return {k: float(total.get(k, 0.0)) for k in range(24)}


def anchors_sent(endpoint: Endpoint) -> set[pd.Timestamp]:
    """The anchor of every row predicted."""
    table = endpoint.payloads[-1]['predict']['instance_table']
    at = table['columns'].index('__kumo_anchor_time')
    return {pd.Timestamp(row[at]).tz_localize(None) for row in table['rows']}


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_a_class_query_scores_the_share_predicted_right(
    source, tmp_path, requests_mock
):
    """A query with no time window holds back customers, and scores the
    share whose preference the model names.

    Assumptions:
    - The model answers 'a' for every customer.
    - Customer `k` prefers 'abc'[k % 3].
    """
    endpoint = Endpoint(requests_mock, lambda _: 'a')
    with (
        described(source, purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        report = PredictiveQuery(PREFERENCE, schema).accuracy_report(
            client, model=KumoRelational(), held_back=5
        )
    ids = list(report.rows.id)
    assert len(set(ids)) == 5
    assert list(report.rows.actual) == [preference(k) for k in ids]
    assert list(report.rows.predicted) == ['a'] * 5
    assert report.metric == 'share correct'
    assert report.score == sum(preference(k) == 'a' for k in ids) / 5
    assert (report.held_back, report.anchor_time) == (5, None)
    assert report.model_calls == len(endpoint.payloads) == 1


def test_a_number_query_scores_the_mean_absolute_error(tmp_path, requests_mock):
    """A number is scored by the mean absolute error of the predictions.

    Assumptions:
    - The model answers 200.0 for every customer.
    - Each actual is the customer's spend in the latest complete window.
    """
    Endpoint(requests_mock, lambda _: 200.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        report = PredictiveQuery(SPENT, schema).accuracy_report(
            client, model=KumoRelational(), held_back=5
        )
    actual = spent(LATEST)
    ids = list(report.rows.id)
    assert list(report.rows.actual) == [actual[k] for k in ids]
    assert report.metric == 'mean absolute error'
    assert report.score == pytest.approx(
        sum(abs(200.0 - actual[k]) for k in ids) / 5
    )


def test_a_windowed_query_is_scored_at_the_latest_complete_window(
    tmp_path, requests_mock
):
    """With no `anchor_time`, a windowed query is scored at the latest date
    whose window is complete, and the model is asked at that date.

    Assumptions:
    - The model answers yes for every customer.
    - A customer's answer is whether they spent over 200 in the window.
    """
    endpoint = Endpoint(requests_mock, lambda _: True)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        with pytest.warns(
            SDMWarning, match='accuracy report may score incomplete'
        ):
            report = PredictiveQuery(SPENT_OVER_200, schema).accuracy_report(
                client, model=KumoRelational(), held_back=5
            )
    over = {k: total > 200 for k, total in spent(LATEST).items()}
    ids = list(report.rows.id)
    assert report.anchor_time == LATEST
    assert anchors_sent(endpoint) == {LATEST}
    assert list(report.rows.actual) == [over[k] for k in ids]
    assert report.metric == 'share correct'
    assert report.score == sum(over[k] for k in ids) / 5


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_only_complete_periods_are_scored(source, tmp_path, requests_mock):
    """A late sale for one customer does not confirm all customers' sales."""
    tables = purchases()
    sales = tables['Sales']
    tables['Sales'] = sales[
        (sales.PurchasedAt <= LATEST) | (sales.CustomerKey == 0)
    ]
    coverage = {'Sales': [['2023-12-01', '2024-04-15']]}
    endpoint = Endpoint(requests_mock, lambda _: 0.0)
    with (
        described(source, tables, tmp_path, expect_time_bounds=False) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        query = PredictiveQuery(SPENT, schema)
        with pytest.raises(StructuredDataError, match='anchor_time') as error:
            query.accuracy_report(
                client,
                model=KumoRelational(),
                held_back=5,
                anchor_time=LATEST,
                data_coverage=coverage,
            )
        assert error.value.code == 'INVALID_REQUEST'
        assert not endpoint.payloads
        report = query.accuracy_report(
            client, model=KumoRelational(), held_back=5, data_coverage=coverage
        )
    latest = pd.Timestamp('2024-03-16') - pd.Timedelta(1, 'ns')
    assert report.anchor_time == latest
    assert anchors_sent(endpoint) == {latest.floor('us')}
    totals = spent(latest)
    assert list(report.rows.actual) == [totals[k] for k in report.rows.id]
    assert report.score == pytest.approx(report.rows.actual.mean())


def test_coverage_of_a_condition_still_limits_the_score(
    tmp_path, requests_mock
):
    """Only even-numbered customers have updates in the last covered month."""
    tables = purchases()
    details = tables['CustomerDetails']
    details['UpdatedAt'] = pd.to_datetime(
        details.CustomerKey.map(
            lambda k: '2024-03-01' if k % 2 else '2024-04-01'
        )
    )
    Endpoint(requests_mock, lambda _: 0.0)
    with (
        described('frames', tables, tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        schema['CustomerDetails'].time_column = 'UpdatedAt'
        query = PredictiveQuery(
            SPENT + ' WHERE COUNT(CustomerDetails.*, -30, 0, days) > 0',
            schema,
        )
        with pytest.warns(SDMWarning, match='Sales.*accuracy report'):
            report = query.accuracy_report(
                client,
                model=KumoRelational(),
                held_back=5,
                data_coverage={
                    'CustomerDetails': [['2023-12-01', '2024-04-15']]
                },
            )
    assert report.held_back == 5
    assert (report.rows.id % 2 == 0).all()
    assert report.anchor_time == pd.Timestamp('2024-04-15') - pd.Timedelta(
        1, 'ns'
    )


def test_confirmed_quiet_month_counts_as_zero(tmp_path, requests_mock):
    """A full month with no sales is valid even after the last recorded sale."""
    endpoint = Endpoint(requests_mock, lambda _: 1.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        query = PredictiveQuery(SPENT.replace('30, days', '1, months'), schema)
        report = query.accuracy_report(
            client,
            model=KumoRelational(),
            held_back=5,
            data_coverage={'Sales': [['2023-12-01', '2024-09-01']]},
        )
    assert report.anchor_time == pd.Timestamp('2024-08-01') - pd.Timedelta(
        1, 'ns'
    )
    assert list(report.rows.actual) == [0.0] * 5
    assert report.score == 1.0
    assert len(endpoint.payloads) == 1


@pytest.mark.parametrize(
    'intervals',
    [
        [],
        [['2024-02-01', '2024-02-20'], ['2024-02-21', '2024-03-15']],
    ],
)
def test_no_scoring_window_can_span_a_gap(intervals, tmp_path, requests_mock):
    endpoint = Endpoint(requests_mock, lambda _: 0.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        with pytest.raises(StructuredDataError, match='data_coverage') as error:
            PredictiveQuery(SPENT, schema).accuracy_report(
                client,
                model=KumoRelational(),
                held_back=5,
                data_coverage={'Sales': intervals},
            )
    assert error.value.code == 'INVALID_REQUEST'
    assert not endpoint.payloads


def test_a_windowed_query_is_scored_at_the_anchor_time_given(
    tmp_path, requests_mock
):
    """With `anchor_time`, the rows are held back and predicted at that
    date.

    Assumptions:
    - The model answers 200.0 for every customer.
    """
    given = pd.Timestamp('2024-03-01')
    endpoint = Endpoint(requests_mock, lambda _: 200.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        report = PredictiveQuery(SPENT, schema).accuracy_report(
            client, model=KumoRelational(), held_back=5, anchor_time=given
        )
    actual = spent(given)
    ids = list(report.rows.id)
    assert report.anchor_time == given
    assert anchors_sent(endpoint) == {given}
    assert list(report.rows.actual) == [actual[k] for k in ids]
    assert report.score == pytest.approx(
        sum(abs(200.0 - actual[k]) for k in ids) / 5
    )


def test_an_anchor_time_given_as_text_is_scored_as_its_timestamp(
    tmp_path, requests_mock
):
    """A date given as text holds back and scores the rows that
    `pandas.Timestamp` of it does, at that date.

    Assumptions:
    - The model answers 200.0 for every customer.
    """
    given = pd.Timestamp('2024-03-01')
    endpoint = Endpoint(requests_mock, lambda _: 200.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        query = PredictiveQuery(SPENT, schema)
        reports = [
            query.accuracy_report(
                client, model=KumoRelational(), held_back=5, anchor_time=anchor
            )
            for anchor in ('2024-03-01', given)
        ]
    assert reports[0].anchor_time == reports[1].anchor_time == given
    assert anchors_sent(endpoint) == {given}
    pd.testing.assert_frame_equal(reports[0].rows, reports[1].rows)
    assert reports[0].score == reports[1].score


def test_one_seed_holds_back_the_same_rows_and_another_seed_others(
    tmp_path, requests_mock
):
    """The rows held back are a sample drawn with `random_seed`.

    Assumptions:
    - 24 customers have a known answer; 5 are held back.
    """
    Endpoint(requests_mock, lambda _: 200.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        query = PredictiveQuery(SPENT, schema)

        def held(seed: int) -> list[Any]:
            report = query.accuracy_report(
                client, model=KumoRelational(), held_back=5, random_seed=seed
            )
            return list(report.rows.id)

        first, again, other = held(42), held(42), held(7)
    assert first == again
    assert set(first) != set(other)


def test_more_rows_asked_than_have_answers_holds_back_them_all(
    tmp_path, requests_mock
):
    """Asking for more rows than have a known answer holds back every one
    that has.

    Assumptions:
    - Each of the 24 customers has a spend, possibly 0, in the window.
    """
    Endpoint(requests_mock, lambda _: 200.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        report = PredictiveQuery(SPENT, schema).accuracy_report(
            client, model=KumoRelational(), held_back=1000
        )
    assert report.held_back == 24
    assert sorted(report.rows.id) == list(range(24))
    assert report.model_calls == 1


@pytest.mark.parametrize(
    'query, said',
    [
        (
            'PREDICT SUM(Sales.Amount, 0, 30, days) FORECAST 3 TIMEFRAMES '
            'FOR EACH Customers.CustomerKey',
            'accuracy_report does not score a forecast: it compares one known '
            'answer per held-back row at one past date, and a forecast '
            'answers several periods',
        ),
        (
            'PREDICT LIST_DISTINCT(Sales.ProductKey, 0, 30, days) RANK TOP 2 '
            'FOR EACH Customers.CustomerKey',
            'accuracy_report does not score a ranking: it compares one known '
            'answer per held-back row, and a ranking has no such answer to '
            'compare',
        ),
    ],
    ids=['forecast', 'ranking'],
)
def test_a_forecast_and_a_ranking_are_refused_before_any_read(
    query, said, tmp_path, requests_mock, source_reads
):
    """A forecast and a ranking get no report, refused as a theme the
    report does not serve; nothing is read or sent.

    Assumptions:
    - The shop is in DuckDB, so each read is counted.
    """
    with (
        described('duckdb', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        before = len(source_reads)
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(query, schema).accuracy_report(
                client, model=KumoRelational()
            )
    assert refused.value.code == 'UNSUPPORTED_REQUEST'
    assert refused.value.reason == 'unsupported_theme'
    assert str(refused.value) == f'[UNSUPPORTED_REQUEST] {said}'
    assert len(source_reads) == before
    assert not requests_mock.called


def test_held_back_answers_never_reach_the_model(tmp_path, requests_mock):
    """The same customers held back with other answers in the data send the
    model the same rows, and get the same predictions.

    Assumptions:
    - The model answers the preference most common in its context.
    - The second shop changes the preference of every customer the first
      report held back.
    """

    def commonest(payload: dict[str, Any]) -> str:
        table = payload['context']['instance_table']
        at = table['columns'].index('TARGET')
        return Counter(row[at] for row in table['rows']).most_common(1)[0][0]

    endpoint = Endpoint(requests_mock, commonest)
    reports = []
    held: list[Any] = []
    for changed in (False, True):
        tables = purchases()
        if changed:
            customers = tables['Customers']
            rows = customers.CustomerKey.isin(held)
            customers.loc[rows, 'Preference'] = customers.loc[
                rows, 'Preference'
            ].map({'a': 'b', 'b': 'c', 'c': 'a'})
        with (
            described('frames', tables, tmp_path / str(changed)) as schema,
            SDMClient(URL, max_retries=0) as client,
        ):
            reports.append(
                PredictiveQuery(PREFERENCE, schema).accuracy_report(
                    client, model=KumoRelational(), held_back=5
                )
            )
        held = list(reports[-1].rows.id)
    for payload in endpoint.payloads:
        payload['metadata'].pop('request_id')
    first, second = reports
    assert list(first.rows.id) == list(second.rows.id)
    assert list(first.rows.actual) != list(second.rows.actual)
    assert endpoint.payloads[0] == endpoint.payloads[1]
    assert list(first.rows.predicted) == list(second.rows.predicted)


def test_each_model_call_is_counted(tmp_path, requests_mock):
    """`model_calls` is the number of calls the model answered: one for a
    few rows, and one per `rows_per_call` rows where that is smaller.

    Assumptions:
    - 5 rows are held back.
    """
    endpoint = Endpoint(requests_mock, lambda _: 200.0)
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        query = PredictiveQuery(SPENT, schema)
        one = query.accuracy_report(client, model=KumoRelational(), held_back=5)
        assert one.model_calls == len(endpoint.payloads) == 1
        three = query.accuracy_report(
            client, model=KumoRelational(), held_back=5, rows_per_call=2
        )
    assert three.model_calls == len(endpoint.payloads) - 1 == 3


def test_the_tabular_route_scores_a_single_table(requests_mock):
    """A single table answered by the Tabular model is scored the same way,
    and the rows predicted carry no answer.

    Assumptions:
    - The model answers 'a' for every customer.
    """
    endpoint = Endpoint(requests_mock, lambda _: 'a', key='CustomerKey')
    customers = purchases()['Customers'].assign(
        Score=[float(k % 5) for k in range(24)]
    )
    schema = Schema.from_data(
        {'Customers': customers}, primary_keys={'Customers': 'CustomerKey'}
    )
    with SDMClient(URL, max_retries=0) as client:
        report = PredictiveQuery(PREFERENCE, schema).accuracy_report(
            client, model=KumoTabular(), held_back=5
        )
    ids = list(report.rows.id)
    assert list(report.rows.actual) == [preference(k) for k in ids]
    assert report.score == sum(preference(k) == 'a' for k in ids) / 5
    assert report.model_calls == len(endpoint.payloads) == 1
    sent = endpoint.payloads[0]['predict']['instance_table']['columns']
    assert 'Preference' not in sent


def test_held_back_must_be_a_positive_whole_number(tmp_path):
    """`held_back` below 1 is refused before anything is read.

    Assumptions:
    - None beyond the shop.
    """
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(SPENT, schema).accuracy_report(
                client, model=KumoRelational(), held_back=0
            )
    assert refused.value.code == 'INVALID_REQUEST'
    assert 'held_back is 0' in str(refused.value)


#: The refusal of a held_back that leaves the model nothing to learn from.
TOO_MANY = (
    '[INVALID_REQUEST] holding back {} rows leaves no row with a known '
    'answer for the model to learn from: pass a smaller held_back'
)


@pytest.mark.parametrize(
    'held_back, said',
    [
        (
            100,
            TOO_MANY.format(100)
            + '; 24 rows have a known answer, so hold back fewer than 24',
        ),
        (24, TOO_MANY.format(24)),
    ],
    ids=['more-than-known', 'all-known'],
)
def test_holding_back_every_known_answer_is_refused_before_any_call(
    held_back, said, tmp_path, requests_mock
):
    """A query with no window whose rows with a known answer are all held
    back leaves no context: it is refused before any model call, saying to
    hold back fewer, and how many rows have an answer where that is known.

    Assumptions:
    - All 24 customers have a preference.
    - Asking for 100 draws all 24, so their number is known; asking for 24
      draws 24 and cannot tell whether more exist.
    """
    with (
        described('frames', purchases(), tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(PREFERENCE, schema).accuracy_report(
                client, model=KumoRelational(), held_back=held_back
            )
    assert str(refused.value) == said
    assert not requests_mock.called


def test_the_tabular_route_refuses_holding_back_every_known_answer(
    requests_mock,
):
    """The Tabular route refuses the same way.

    Assumptions:
    - All 24 customers of the single table have a preference.
    """
    customers = purchases()['Customers'].assign(
        Score=[float(k % 5) for k in range(24)]
    )
    schema = Schema.from_data(
        {'Customers': customers}, primary_keys={'Customers': 'CustomerKey'}
    )
    with SDMClient(URL, max_retries=0) as client:
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(PREFERENCE, schema).accuracy_report(
                client, model=KumoTabular(), held_back=100
            )
    assert str(refused.value) == (
        TOO_MANY.format(100)
        + '; 24 rows have a known answer, so hold back fewer than 24'
    )
    assert not requests_mock.called


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_static_answer_with_a_temporal_filter_uses_the_scoring_date(
    source, tmp_path, requests_mock
):
    endpoint = Endpoint(requests_mock, lambda _: 'a')
    with (
        described(
            source, purchases(), tmp_path, expect_time_bounds=False
        ) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        query = PredictiveQuery(
            PREFERENCE + ' WHERE COUNT(Sales.*, -30, 0, days) > 0', schema
        )
        coverage = {'Sales': [['2024-01-01', '2024-04-01']]}
        with pytest.raises(StructuredDataError, match='anchor_time'):
            query.accuracy_report(
                client,
                model=KumoRelational(),
                held_back=5,
                anchor_time=LATEST,
                data_coverage=coverage,
            )
        assert not endpoint.payloads
        at = pd.Timestamp('2024-03-01')
        report = query.accuracy_report(
            client,
            model=KumoRelational(),
            held_back=5,
            anchor_time=at,
            data_coverage=coverage,
        )
    assert report.anchor_time == at
    assert anchors_sent(endpoint) == {at}


def test_incomplete_training_periods_are_excluded_with_partial_coverage(
    tmp_path, requests_mock
):
    tables = purchases()
    tables['CustomerDetails']['UpdatedAt'] = pd.Timestamp('2024-02-01')
    endpoint = Endpoint(requests_mock, lambda _: 0.0)
    with (
        described('frames', tables, tmp_path) as schema,
        SDMClient(URL, max_retries=0) as client,
    ):
        schema['CustomerDetails'].time_column = 'UpdatedAt'
        query = PredictiveQuery(
            SPENT + ' WHERE COUNT(CustomerDetails.*, -30, 0, days) = 0', schema
        )
        with pytest.warns(SDMWarning, match='Sales'):
            query.accuracy_report(
                client,
                model=KumoRelational(),
                held_back=5,
                data_coverage={
                    'CustomerDetails': [['2024-02-10', '2024-04-15']]
                },
            )
    table = endpoint.payloads[0]['context']['instance_table']
    at = table['columns'].index('__kumo_anchor_time')
    assert table['rows']
    assert all(
        pd.Timestamp(row[at]).tz_localize(None) >= pd.Timestamp('2024-03-11')
        for row in table['rows']
    )
