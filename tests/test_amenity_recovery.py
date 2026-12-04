"""Offline regression tests for amenity recovery and honest cache provenance.

Every request is mocked, and every database is isolated in a temporary scratch
folder. Example names below are test response fixtures, never production data.
"""
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app
from local_cache import LocalCache

DAY = 86400
POSITIVE = "amenities-500m-v1"
NEGATIVE = "amenities-error-v1"
COORDINATES = (37.752906, -121.467661)
ITEMS = [
    {"Name": "Example Cafe", "Type": "cafe"},
    {"Name": "Example Market", "Type": "supermarket"},
]


def reply(payload):
    response = Mock()
    response.json.return_value = payload
    return response


def observed_payload(name="New observed cafe"):
    return {"elements": [{"tags": {"name": name, "amenity": "cafe"}}]}


class AmenityRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="amenity_test_", dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.cache = LocalCache(Path(self.temp.name) / "responses.sqlite3")
        self.now = datetime(2026, 12, 3, 12, tzinfo=timezone.utc).timestamp()
        clock = patch.object(app.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        disk = patch.object(app, "DISK_CACHE", self.cache)
        disk.start()
        self.addCleanup(disk.stop)
        network = patch.object(app.requests, "get", side_effect=AssertionError("Unexpected network request"))
        self.get = network.start()
        self.addCleanup(network.stop)
        self.assertEqual(app.BASE_DIR, ROOT)

    def store(self, kind, value, age=0, key=None):
        original_now = self.now
        self.now -= age
        self.cache.put(kind, list(COORDINATES) if key is None else key, value)
        self.now = original_now

    def positive(self, age=60 * DAY, value=None):
        self.store(POSITIVE, [ITEMS, "Live OpenStreetMap"] if value is None else value, age)
        return self.cache.get_record(POSITIVE, list(COORDINATES))

    def lookup(self):
        return app.fetch_amenities(*COORDINATES)

    def assert_recovered(self, result):
        items, source = result
        self.assertEqual(items, ITEMS)
        self.assertEqual(source, "Cached OpenStreetMap (saved 2026-10-04 UTC; live refresh unavailable)")
        self.assertNotIn("last 24 hours", source)

    def test_timeout_recovers_saved_records_without_rewriting_timestamp(self):
        original = self.positive()
        self.get.side_effect = app.requests.Timeout("mock timeout")
        self.assert_recovered(self.lookup())
        self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)
        self.assertIn("mock timeout", self.cache.get(NEGATIVE, list(COORDINATES), 120))
        self.get.assert_called_once()

    def test_http_502_recovers_saved_records_without_rewriting_timestamp(self):
        original = self.positive()
        failed = Mock()
        failed.raise_for_status.side_effect = app.requests.HTTPError("502 Bad Gateway")
        self.get.side_effect = None
        self.get.return_value = failed
        self.assert_recovered(self.lookup())
        failed.json.assert_not_called()
        self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)
        self.get.assert_called_once()

    def test_recent_error_uses_stale_positive_without_network(self):
        original = self.positive()
        self.store(NEGATIVE, "Amenity lookup unavailable: earlier failure", age=60)
        self.assert_recovered(self.lookup())
        self.get.assert_not_called()
        self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)

    def test_error_cooldown_expires_and_first_success_clears_it(self):
        self.positive()
        self.store(NEGATIVE, "Amenity lookup unavailable: earlier failure")
        self.assert_recovered(self.lookup())
        self.get.assert_not_called()
        self.now += 121
        self.get.side_effect = None
        self.get.return_value = reply(observed_payload())
        items, source = self.lookup()
        self.assertEqual(items, [{"Name": "New observed cafe", "Type": "cafe"}])
        self.assertEqual(source, "Live OpenStreetMap")
        self.assertIsNone(self.cache.get_record(NEGATIVE, list(COORDINATES)))
        self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES))["saved_at"], self.now)
        self.get.assert_called_once()

    def test_fresh_success_is_authoritative_and_avoids_network(self):
        original = self.positive(age=DAY - 1)
        self.store(NEGATIVE, "Amenity lookup unavailable: unrelated old error")
        items, source = self.lookup()
        self.assertEqual(items, ITEMS)
        self.assertEqual(source, "Cached OpenStreetMap (last 24 hours)")
        self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)
        self.get.assert_not_called()

    def test_24_hour_boundary_triggers_refresh(self):
        self.positive(age=DAY)
        self.get.side_effect = None
        self.get.return_value = reply(observed_payload())
        items, source = self.lookup()
        self.assertEqual(items[0]["Name"], "New observed cafe")
        self.assertEqual(source, "Live OpenStreetMap")
        self.get.assert_called_once()

    def test_recovery_expires_at_90_day_boundary(self):
        for age, recover in ((90 * DAY - 1, True), (90 * DAY, False), (91 * DAY, False)):
            with self.subTest(age=age):
                self.cache.delete(NEGATIVE, list(COORDINATES))
                original = self.positive(age=age)
                self.get.side_effect = app.requests.Timeout("mock timeout")
                items, source = self.lookup()
                self.assertEqual(items, ITEMS if recover else [])
                self.assertEqual("live refresh unavailable" in source, recover)
                if not recover:
                    self.assertTrue(source.startswith("Amenity lookup unavailable:"))
                self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)

    def test_stale_empty_success_is_not_recovered_as_current_data(self):
        original = self.positive(value=[[], "No amenities returned"])
        self.get.side_effect = app.requests.Timeout("mock timeout")
        items, source = self.lookup()
        self.assertEqual(items, [])
        self.assertTrue(source.startswith("Amenity lookup unavailable:"))
        self.assertNotIn("Cached OpenStreetMap", source)
        self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)

    def test_valid_live_empty_replaces_old_positive_and_clears_error(self):
        self.positive()
        self.store(NEGATIVE, "Amenity lookup unavailable: earlier failure", age=121)
        self.get.side_effect = None
        self.get.return_value = reply({"elements": []})
        self.assertEqual(self.lookup(), ([], "No amenities returned"))
        record = self.cache.get_record(POSITIVE, list(COORDINATES))
        self.assertEqual(record, {"value": [[], "No amenities returned"], "saved_at": self.now})
        self.assertIsNone(self.cache.get_record(NEGATIVE, list(COORDINATES)))
        self.get.reset_mock()
        self.get.side_effect = AssertionError("Fresh valid empty response must be respected")
        items, source = self.lookup()
        self.assertEqual(items, [])
        self.assertEqual(source, "Cached OpenStreetMap (last 24 hours)")
        self.get.assert_not_called()

    def test_no_saved_positive_and_timeout_produces_no_invented_amenities(self):
        self.get.side_effect = app.requests.Timeout("mock timeout")
        items, source = self.lookup()
        self.assertEqual(items, [])
        self.assertTrue(source.startswith("Amenity lookup unavailable:"))
        self.assertIsNone(self.cache.get_record(POSITIVE, list(COORDINATES)))

    def test_malformed_fresh_cache_is_ignored_and_live_response_attempted(self):
        malformed = (
            {"unexpected": "object"},
            "not a pair",
            [ITEMS],
            ["not a list", "Live OpenStreetMap"],
            [[{"Name": "", "Type": "cafe"}], "Live OpenStreetMap"],
            [[{"Name": "Example Cafe"}], "Live OpenStreetMap"],
            [ITEMS, None],
        )
        for value in malformed:
            with self.subTest(value=value):
                self.positive(age=60, value=value)
                self.get.reset_mock()
                self.get.side_effect = None
                self.get.return_value = reply(observed_payload())
                self.assertEqual(self.lookup(), ([{"Name": "New observed cafe", "Type": "cafe"}], "Live OpenStreetMap"))
                self.get.assert_called_once()

    def test_malformed_or_partial_live_payload_never_overwrites_positive(self):
        malformed = (
            None,
            [],
            {},
            {"elements": {}},
            {"elements": [None]},
            {"elements": [{"tags": []}]},
            {"elements": [{"tags": {"name": ["invalid"], "amenity": "cafe"}}]},
            {"elements": [{"tags": {"name": "Example", "amenity": 123}}]},
            {"elements": observed_payload()["elements"], "remark": "runtime error: Query timed out"},
        )
        for payload in malformed:
            with self.subTest(payload=payload):
                self.cache.delete(NEGATIVE, list(COORDINATES))
                original = self.positive()
                self.get.side_effect = None
                self.get.return_value = reply(payload)
                self.assert_recovered(self.lookup())
                self.assertEqual(self.cache.get_record(POSITIVE, list(COORDINATES)), original)

    def test_invalid_coordinates_are_rejected_without_request_or_cache_write(self):
        for coordinates in ((float("nan"), -121), (37, float("inf")), (91, -121), (37, -181), ("panda express", "fast_food")):
            with self.subTest(coordinates=coordinates), self.assertRaises(ValueError):
                app.fetch_amenities(*coordinates)
        self.get.assert_not_called()
        self.assertFalse(self.cache.path.exists())

    def test_legacy_name_keys_cannot_supply_a_coordinate_lookup(self):
        self.store(POSITIVE, [ITEMS, "Live OpenStreetMap"], key=["panda express", "fast_food"])
        self.get.side_effect = app.requests.Timeout("mock timeout")
        items, source = self.lookup()
        self.assertEqual(items, [])
        self.assertTrue(source.startswith("Amenity lookup unavailable:"))
        self.get.assert_called_once()
        self.assertIsNone(self.cache.get_record(POSITIVE, list(COORDINATES)))

    def test_live_query_preserves_radius_timeouts_and_osm_categories(self):
        self.get.side_effect = None
        self.get.return_value = reply({"elements": [
            {"tags": {"name": "Example Cafe", "amenity": "cafe"}},
            {"tags": {"name": "Example Cafe", "amenity": "cafe"}},
            {"tags": {"amenity": "toilets"}},
            {"tags": {"shop": "supermarket"}},
        ]})
        items, _ = self.lookup()
        self.assertEqual(items, [
            {"Name": "Example Cafe", "Type": "cafe"},
            {"Name": "Public Restroom", "Type": "toilets"},
        ])
        kwargs = self.get.call_args.kwargs
        self.assertEqual(kwargs["timeout"], (3, 8))
        query = kwargs["params"]["data"]
        self.assertEqual(query.count("around:500,37.752906,-121.467661"), 2)
        self.assertIn("toilets|restaurant|cafe|fast_food", query)
        self.assertIn("supermarket|convenience|department_store|mall", query)

    def test_popup_shows_saved_date_and_escapes_provenance(self):
        self.positive()
        self.get.side_effect = app.requests.Timeout("mock timeout")
        _, source = self.lookup()
        row = dict(
            AddressTitle="Example station", Town="Example town", Operator="Example operator",
            MaxPowerKW=250, FastChargeCount=1, EstimatedBatteryAtArrivalPct=25,
            ChargeTargetPct=80, RealisticChargeTimeMin=15, EstimatedChargingCost=12,
            DistanceToActualRouteMiles=.2, DistanceToDestinationMiles=100,
            EstimatedBatteryAtDestinationPct=46.7, CanReachDestination=True,
            NextLegStatus="Can reach destination with reserve", PopupAmenities="Example Cafe",
            RecommendationScore=75, AmenitySource=source,
        )
        rendered = app.popup_html(row, 1, "Lake Tahoe, CA")
        self.assertIn("saved 2026-10-04 UTC; live refresh unavailable", rendered)
        self.assertIn("Example Cafe", rendered)
        row["AmenitySource"] = source + " <script>bad()</script>"
        rendered = app.popup_html(row, 1, "Lake Tahoe, CA")
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
