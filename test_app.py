"""
Unit and Integration Test Suite for Indian Railways PNR Forecast & Trip Planner Application
Tests Flask REST API endpoints, model inference integrity, probability calibration,
train searching with real-time AI probability, and ticket reservation.
"""

import os
import unittest
import json
import tempfile
import warnings

# Use a throwaway database so tests never touch data/railpredict.db
_TEST_DB_DIR = tempfile.mkdtemp(prefix="railpredict_test_")
os.environ["RAILPREDICT_DB"] = os.path.join(_TEST_DB_DIR, "test.db")

from app import app
import database as db

warnings.filterwarnings("ignore")

class TestIRCTCPNRApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()
        cls.client.post("/login", data={"username": "demo", "password": "demo123"})

    def test_01_index_route(self):
        """Verify the main UI page loads successfully"""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"RailPredict", response.data)
        self.assertIn(b"Berth Confirmation", response.data)

    def test_02_corridors_api(self):
        """Verify corridors metadata endpoint"""
        response = self.client.get("/api/corridors")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "success")
        self.assertIn("Delhi-Mumbai", data["corridors"])
        self.assertIn("Bangalore-Chennai", data["corridors"])
        self.assertTrue(len(data["quotas"]) >= 3)
        self.assertTrue(len(data["classes"]) >= 5)

    def test_03_metrics_api(self):
        """Verify model performance metrics endpoint"""
        response = self.client.get("/api/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "success")
        rf = data["metrics"]["random_forest"]
        self.assertGreater(rf["accuracy"], 0.75)
        self.assertGreater(rf["roc_auc"], 0.85)
        self.assertIn("true_positive", rf["confusion_matrix"])

    def test_04_predict_high_confirmation_scenario(self):
        """Test high confirmation scenario: small waitlist, large lead time, GNWL"""
        payload = {
            "corridor": "Delhi-Mumbai",
            "train_category": "Rajdhani/VB",
            "coach_class": "3A",
            "quota": "GNWL",
            "current_wl": 5,
            "lead_time_days": 35,
            "is_festive_season": 0,
            "is_weekend": 0
        }
        response = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        res = response.get_json()
        self.assertEqual(res["status"], "success")
        data = res["data"]
        
        self.assertGreaterEqual(data["probability_pct"], 65.0)
        self.assertIn(data["risk_tier"], ["HIGH", "MEDIUM"])
        self.assertTrue(len(data["trajectory"]) > 0)
        self.assertEqual(len(data["quota_comparison"]), 3)
        self.assertTrue(len(data["class_alternatives"]) > 0)

    def test_05_predict_low_confirmation_scenario(self):
        """Test low confirmation scenario: high waitlist, small lead time, PQWL"""
        payload = {
            "corridor": "Delhi-Bangalore",
            "train_category": "Superfast",
            "coach_class": "SL",
            "quota": "PQWL",
            "current_wl": 95,
            "lead_time_days": 2,
            "is_festive_season": 1,
            "is_weekend": 1
        }
        response = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        res = response.get_json()
        data = res["data"]
        
        self.assertLessEqual(data["probability_pct"], 35.0)
        self.assertEqual(data["risk_tier"], "LOW")
        self.assertEqual(data["recommendation"], "Immediate Alternate Strategy Required")

    def test_06_quota_clearing_dynamics(self):
        """Verify that GNWL probability is significantly higher than PQWL for identical conditions"""
        base_payload = {
            "corridor": "Delhi-Kolkata",
            "train_category": "Superfast",
            "coach_class": "3A",
            "current_wl": 30,
            "lead_time_days": 15,
            "is_festive_season": 0,
            "is_weekend": 0
        }
        
        payload_gnwl = base_payload.copy()
        payload_gnwl["quota"] = "GNWL"
        
        payload_pqwl = base_payload.copy()
        payload_pqwl["quota"] = "PQWL"
        
        res_gnwl = self.client.post("/api/predict", data=json.dumps(payload_gnwl), content_type="application/json").get_json()["data"]
        res_pqwl = self.client.post("/api/predict", data=json.dumps(payload_pqwl), content_type="application/json").get_json()["data"]
        
        self.assertGreater(res_gnwl["probability_pct"], res_pqwl["probability_pct"])

    def test_07_simulate_endpoint(self):
        """Verify What-If sensitivity matrix generation"""
        payload = {
            "corridor": "Delhi-Mumbai",
            "train_category": "Rajdhani/VB",
            "coach_class": "3A",
            "quota": "GNWL",
            "is_festive_season": 0,
            "is_weekend": 0
        }
        response = self.client.post("/api/simulate", data=json.dumps(payload), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        res = response.get_json()
        self.assertEqual(res["status"], "success")
        self.assertEqual(len(res["days_headers"]), 6)
        self.assertEqual(len(res["matrix"]), 6)
        wl5_scores = res["matrix"][0]["scores"]
        wl100_scores = res["matrix"][-1]["scores"]
        self.assertGreater(wl5_scores[0]["probability_pct"], wl100_scores[0]["probability_pct"])

    def test_08_search_trains_api(self):
        """Verify the Trip Planner train search with dynamic AI probability badges"""
        response = self.client.get("/api/search_trains?corridor=Delhi-Mumbai&date=2026-12-01&class=3A&quota=GNWL")
        self.assertEqual(response.status_code, 200)
        res = response.get_json()
        self.assertEqual(res["status"], "success")
        self.assertTrue(len(res["trains"]) >= 3)
        self.assertIsNotNone(res["split_journey"])
        
        first_train = res["trains"][0]
        self.assertIn("class_options", first_train)
        self.assertTrue(len(first_train["class_options"]) > 0)
        # Check that AI probability is calculated for each class
        for c in first_train["class_options"]:
            self.assertIn("ai_probability", c)
            self.assertIn("fare", c)

    def test_09_book_ticket_api(self):
        """Verify ticket booking and Electronic Reservation Slip (ERS) generation"""
        booking_payload = {
            "train_number": "12952",
            "train_name": "Mumbai Tejas Rajdhani",
            "coach_class": "3A",
            "quota": "GNWL",
            "travel_date": "2026-12-05",
            "corridor": "Delhi-Mumbai",
            "total_fare": 2040.0,
            "availability": "AVL 14",
            "passengers": [
                {"name": "Aarav Mehta", "age": 29, "gender": "Male", "berth_pref": "Lower Berth"}
            ]
        }
        response = self.client.post("/api/book_ticket", data=json.dumps(booking_payload), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        res = response.get_json()
        self.assertEqual(res["status"], "success")
        ticket = res["ticket"]
        self.assertTrue(len(ticket["pnr"]) == 11) # e.g. 248-1849201
        self.assertEqual(ticket["passengers"][0]["name"], "Aarav Mehta")
        self.assertIn("CONFIRMED", ticket["passengers"][0]["booking_status"])

    def test_10_tatkal_status_api(self):
        """Verify live Tatkal countdown status endpoint"""
        response = self.client.get("/api/tatkal_status")
        self.assertEqual(response.status_code, 200)
        res = response.get_json()
        self.assertEqual(res["status"], "success")
        self.assertIn("ac_tatkal", res)
        self.assertIn("seconds_left", res["ac_tatkal"])

    def test_11_festive_and_weekend_prediction_accuracy(self):
        """Verify that festive rush and weekend travel accurately reduce confirmation probability"""
        base_payload = {
            "corridor": "Delhi-Mumbai",
            "train_category": "Rajdhani/VB",
            "coach_class": "3A",
            "quota": "GNWL",
            "current_wl": 15,
            "lead_time_days": 10
        }
        
        # 1. Normal weekday
        p_normal = self.client.post("/api/predict", 
            data=json.dumps({**base_payload, "is_festive_season": 0, "is_weekend": 0}), 
            content_type="application/json"
        ).get_json()["data"]["probability_pct"]
        
        # 2. Weekend travel
        p_weekend = self.client.post("/api/predict", 
            data=json.dumps({**base_payload, "is_festive_season": 0, "is_weekend": 1}), 
            content_type="application/json"
        ).get_json()["data"]["probability_pct"]
        
        # 3. Festive season
        p_festive = self.client.post("/api/predict", 
            data=json.dumps({**base_payload, "is_festive_season": 1, "is_weekend": 0}), 
            content_type="application/json"
        ).get_json()["data"]["probability_pct"]
        
        # 4. Both Festive + Weekend
        p_both = self.client.post("/api/predict", 
            data=json.dumps({**base_payload, "is_festive_season": 1, "is_weekend": 1}), 
            content_type="application/json"
        ).get_json()["data"]["probability_pct"]
        
        # Assert logical ordering and accuracy
        self.assertGreater(p_normal, p_weekend, "Weekend travel should have lower confirmation than normal weekday")
        self.assertGreater(p_normal, p_festive, "Festive rush should significantly reduce confirmation likelihood")
        self.assertGreater(p_normal, p_both, "Festive weekend should have much lower confirmation than normal")
        self.assertGreater(p_weekend, p_festive, "Festive rush should be more severe than standard weekend")

    def test_12_search_trains_festive_and_weekend_handling(self):
        """Verify that train search endpoint respects festive and weekend parameters and auto-detects weekends"""
        # Normal search
        res_normal = self.client.get(
            "/api/search_trains?corridor=Delhi-Mumbai&date=2026-12-01&class=3A&quota=GNWL&is_festive_season=0&is_weekend=0"
        ).get_json()
        self.assertEqual(res_normal["is_festive_season"], 0)
        self.assertEqual(res_normal["is_weekend"], 0)
        
        # Festive search
        res_festive = self.client.get(
            "/api/search_trains?corridor=Delhi-Mumbai&date=2026-12-01&class=3A&quota=GNWL&is_festive_season=1&is_weekend=0"
        ).get_json()
        self.assertEqual(res_festive["is_festive_season"], 1)
        
        # Find a waitlisted option across trains to compare
        normal_wl_prob = None
        festive_wl_prob = None
        for t_norm, t_fest in zip(res_normal["trains"], res_festive["trains"]):
            for opt_n, opt_f in zip(t_norm["class_options"], t_fest["class_options"]):
                if "WL" in opt_n["availability"]:
                    normal_wl_prob = opt_n["ai_probability"]
                    festive_wl_prob = opt_f["ai_probability"]
                    break
            if normal_wl_prob is not None:
                break
                
        self.assertIsNotNone(normal_wl_prob)
        self.assertIsNotNone(festive_wl_prob)
        self.assertGreater(normal_wl_prob, festive_wl_prob, "Waitlisted train should have lower probability during festive rush")
        
        # Test auto-detection of weekend from Saturday date (2026-12-05 is a Saturday)
        res_wknd_auto = self.client.get(
            "/api/search_trains?corridor=Delhi-Mumbai&date=2026-12-05&class=3A&quota=GNWL"
        ).get_json()
        self.assertEqual(res_wknd_auto["is_weekend"], 1, "Saturday should be auto-detected as weekend")

    def test_13_low_probability_suggests_alternative_trains(self):
        """Low chance forecast returns better trains on the same corridor, ready to book"""
        payload = {
            "corridor": "Delhi-Bangalore",
            "train_category": "Superfast",
            "coach_class": "SL",
            "quota": "PQWL",
            "current_wl": 95,
            "lead_time_days": 2,
            "is_festive_season": 1,
            "is_weekend": 1
        }
        data = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json").get_json()["data"]
        alt = data["alternatives"]
        self.assertIsNotNone(alt, "Low probability must include alternative trains")
        self.assertEqual(alt["corridor"], "Delhi-Bangalore")
        self.assertGreater(len(alt["trains"]), 0)
        probs = [t["ai_probability"] for t in alt["trains"]]
        self.assertEqual(probs, sorted(probs, reverse=True), "Best chance must come first")
        for t in alt["trains"]:
            self.assertGreater(t["ai_probability"], data["probability_pct"])
            for key in ("train_number", "train_name", "coach_class", "fare", "availability"):
                self.assertIn(key, t)

    def test_14_alternatives_exclude_current_ticket(self):
        """The train/class being forecast is never suggested as its own alternative"""
        from app import CORRIDOR_METADATA
        train = CORRIDOR_METADATA["Delhi-Bangalore"]["popular_trains"][0]
        cls = train["classes"][-1]
        payload = {
            "corridor": "Delhi-Bangalore", "train_number": train["number"],
            "train_category": train["category"], "coach_class": cls, "quota": "PQWL",
            "current_wl": 95, "lead_time_days": 2, "is_festive_season": 1, "is_weekend": 1
        }
        data = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json").get_json()["data"]
        for t in data["alternatives"]["trains"]:
            self.assertFalse(t["train_number"] == train["number"] and t["coach_class"] == cls)

    def test_15_high_probability_has_no_alternatives(self):
        """No rescue section when the ticket is already likely to confirm"""
        payload = {
            "corridor": "Delhi-Mumbai", "train_category": "Rajdhani/VB", "coach_class": "3A",
            "quota": "GNWL", "current_wl": 2, "lead_time_days": 30,
            "is_festive_season": 0, "is_weekend": 0
        }
        data = self.client.post("/api/predict", data=json.dumps(payload), content_type="application/json").get_json()["data"]
        self.assertGreaterEqual(data["probability_pct"], 50.0)
        self.assertIsNone(data["alternatives"])

class TestLogin(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_app_opens_on_login_page(self):
        """Signed-out visitors to the home page are sent to the login page"""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/login"))
        page = self.client.get("/login")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Welcome back", page.data)

    def test_api_requires_login(self):
        response = self.client.get("/api/corridors")
        self.assertEqual(response.status_code, 401)

    def test_wrong_password_is_rejected(self):
        response = self.client.post("/login", data={"username": "demo", "password": "wrong"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Incorrect username or password", response.data)
        self.assertEqual(self.client.get("/").status_code, 302)

    def test_demo_login_and_logout(self):
        response = self.client.post("/login", data={"username": "demo", "password": "demo123"})
        self.assertEqual(response.status_code, 302)
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Demo Traveller", home.data)
        self.client.get("/logout")
        self.assertEqual(self.client.get("/").status_code, 302)

    def test_old_login_cookie_does_not_cause_redirect_loop(self):
        """A login saved before the database existed (username but no user_id) must land on the login page"""
        with self.client.session_transaction() as sess:
            sess["username"] = "demo"
            sess["full_name"] = "Demo Traveller"
        res = self.client.get("/")
        self.assertEqual(res.status_code, 302)
        self.assertTrue(res.headers["Location"].endswith("/login"))
        self.assertEqual(self.client.get("/login").status_code, 200, "Login page must show, not redirect")

    def test_login_for_deleted_account_is_cleared(self):
        with self.client.session_transaction() as sess:
            sess["user_id"] = 999999
            sess["username"] = "ghost"
        self.assertEqual(self.client.get("/login").status_code, 200)
        self.assertEqual(self.client.get("/api/my_tickets").status_code, 401)

    def test_signup_validation(self):
        response = self.client.post("/signup", data={
            "full_name": "Test User", "username": "demo",
            "password": "secret1", "confirm_password": "secret1"
        })
        self.assertIn(b"already taken", response.data)
        response = self.client.post("/signup", data={
            "full_name": "Test User", "username": "newuser",
            "password": "secret1", "confirm_password": "different"
        })
        self.assertIn(b"do not match", response.data)

class TestDatabase(unittest.TestCase):
    """Accounts, login history and ticket history are stored in SQLite"""

    def _client(self, username="demo", password="demo123"):
        client = app.test_client()
        client.post("/login", data={"username": username, "password": password})
        return client

    def _book(self, client, availability="AVL 14", travel_date="2099-01-15"):
        payload = {
            "train_number": "12952", "train_name": "Mumbai Tejas Rajdhani", "coach_class": "3A",
            "quota": "GNWL", "travel_date": travel_date, "corridor": "Delhi-Mumbai",
            "total_fare": 2040.0, "availability": availability,
            "passengers": [{"name": "Asha Rao", "age": 34, "gender": "Female", "berth_pref": "Lower Berth"}]
        }
        res = client.post("/api/book_ticket", data=json.dumps(payload), content_type="application/json")
        self.assertEqual(res.status_code, 200)
        return res.get_json()["ticket"]

    def test_signup_creates_user_in_database(self):
        client = app.test_client()
        res = client.post("/signup", data={"full_name": "Ravi Kumar", "username": "ravi_k",
                                           "password": "secret12", "confirm_password": "secret12"})
        self.assertEqual(res.status_code, 302)
        user = db.get_user_by_username("ravi_k")
        self.assertIsNotNone(user)
        self.assertEqual(user["full_name"], "Ravi Kumar")
        self.assertNotEqual(user["password_hash"], "secret12", "Password must be stored hashed")
        # a fresh client can log in with the stored account
        fresh = self._client("ravi_k", "secret12")
        self.assertEqual(fresh.get("/").status_code, 200)

    def test_login_attempts_are_recorded(self):
        app.test_client().post("/login", data={"username": "demo", "password": "nope"})
        client = self._client()
        history = client.get("/api/account").get_json()["login_history"]
        self.assertTrue(history[0]["success"])
        self.assertIn(0, [h["success"] for h in history], "Failed attempt must be logged too")
        self.assertIsNotNone(db.get_user_by_username("demo")["last_login_at"])

    def test_booking_is_saved_and_survives_new_session(self):
        ticket = self._book(self._client())
        self.assertEqual(ticket["status"], "BOOKED")
        self.assertEqual(ticket["passengers"][0]["name"], "Asha Rao")
        # A brand-new login (like after a server restart) still sees the ticket
        tickets = self._client().get("/api/my_tickets").get_json()["tickets"]
        self.assertIn(ticket["pnr"], [t["pnr"] for t in tickets])

    def test_users_only_see_their_own_tickets(self):
        demo_ticket = self._book(self._client())
        other = app.test_client()
        other.post("/signup", data={"full_name": "Meera", "username": "meera_s",
                                    "password": "secret12", "confirm_password": "secret12"})
        other_tickets = other.get("/api/my_tickets").get_json()["tickets"]
        self.assertNotIn(demo_ticket["pnr"], [t["pnr"] for t in other_tickets])
        # and cannot cancel someone else's ticket
        res = other.post(f"/api/tickets/{demo_ticket['pnr']}/cancel")
        self.assertEqual(res.status_code, 404)

    def test_cancel_ticket_updates_status_and_stats(self):
        client = self._client()
        before = client.get("/api/my_tickets").get_json()["stats"]
        ticket = self._book(client)
        res = client.post(f"/api/tickets/{ticket['pnr']}/cancel")
        self.assertEqual(res.status_code, 200)
        cancelled = res.get_json()["ticket"]
        self.assertEqual(cancelled["status"], "CANCELLED")
        self.assertIsNotNone(cancelled["cancelled_at"])
        self.assertEqual(cancelled["passengers"][0]["current_status"], "CANCELLED")
        # cancelling twice is refused
        self.assertEqual(client.post(f"/api/tickets/{ticket['pnr']}/cancel").status_code, 409)
        after = client.get("/api/my_tickets").get_json()["stats"]
        self.assertEqual(after["total"], before["total"] + 1)
        self.assertEqual(after["cancelled"], before["cancelled"] + 1)
        self.assertAlmostEqual(after["total_spent"], before["total_spent"], places=2)

    def test_stats_split_upcoming_and_completed(self):
        client = app.test_client()
        client.post("/signup", data={"full_name": "Stats User", "username": "stats_u",
                                     "password": "secret12", "confirm_password": "secret12"})
        self._book(client, travel_date="2099-03-01")
        self._book(client, travel_date="2020-03-01", availability="WL 12")
        stats = client.get("/api/my_tickets").get_json()["stats"]
        self.assertEqual((stats["total"], stats["upcoming"], stats["completed"]), (2, 1, 1))
        tickets = client.get("/api/my_tickets").get_json()["tickets"]
        self.assertEqual(sorted(t["is_upcoming"] for t in tickets), [False, True])

class TestTwoFactor(unittest.TestCase):
    """Authenticator-app 2FA: setup, login, backup codes, replay and lockout protection"""

    _counter = 0

    def _new_user_with_2fa(self):
        import pyotp, time as _t
        TestTwoFactor._counter += 1
        username = f"tfa_user{TestTwoFactor._counter}"
        client = app.test_client()
        client.post("/signup", data={"full_name": "TFA User", "username": username,
                                     "password": "secret12", "confirm_password": "secret12"})
        setup = client.post("/api/2fa/setup").get_json()
        self.assertEqual(setup["status"], "success")
        self.assertIn("<svg", setup["qr_svg"])
        secret = setup["manual_key"].replace(" ", "")
        totp = pyotp.TOTP(secret)
        enable = client.post("/api/2fa/enable", data=json.dumps({"code": totp.now()}),
                             content_type="application/json").get_json()
        self.assertEqual(enable["status"], "success")
        self.assertEqual(len(enable["backup_codes"]), 8)
        client.get("/logout")
        return username, totp, enable["backup_codes"], _t

    def _password_step(self, client, username):
        res = client.post("/login", data={"username": username, "password": "secret12"})
        self.assertEqual(res.status_code, 302)
        self.assertTrue(res.headers["Location"].endswith("/login/2fa"))

    def test_wrong_setup_code_does_not_enable(self):
        client = app.test_client()
        client.post("/signup", data={"full_name": "X", "username": "tfa_wrongsetup",
                                     "password": "secret12", "confirm_password": "secret12"})
        client.post("/api/2fa/setup")
        res = client.post("/api/2fa/enable", data=json.dumps({"code": "000000"}), content_type="application/json")
        self.assertEqual(res.status_code, 400)
        self.assertFalse(db.get_user_by_username("tfa_wrongsetup")["totp_enabled"])

    def test_password_alone_is_not_enough(self):
        username, totp, _, _t = self._new_user_with_2fa()
        client = app.test_client()
        self._password_step(client, username)
        self.assertEqual(client.get("/api/my_tickets").status_code, 401, "Must not be logged in yet")
        self.assertEqual(client.get("/").status_code, 302)
        page = client.get("/login/2fa")
        self.assertIn(b"Two-factor verification", page.data)

    def test_login_with_app_code(self):
        username, totp, _, _t = self._new_user_with_2fa()
        client = app.test_client()
        self._password_step(client, username)
        bad = client.post("/login/2fa", data={"code": "000000"})
        self.assertIn(b"not correct", bad.data)
        ok = client.post("/login/2fa", data={"code": totp.at(_t.time() + 30)})
        self.assertEqual(ok.status_code, 302)
        self.assertEqual(client.get("/api/my_tickets").status_code, 200)
        history = client.get("/api/account").get_json()["login_history"]
        self.assertEqual((history[0]["success"], history[0]["method"]), (1, "2fa"))
        self.assertIn((0, "2fa"), [(h["success"], h["method"]) for h in history])

    def test_same_code_cannot_be_used_twice(self):
        username, totp, _, _t = self._new_user_with_2fa()
        code = totp.at(_t.time() + 30)
        first = app.test_client()
        self._password_step(first, username)
        self.assertEqual(first.post("/login/2fa", data={"code": code}).status_code, 302)
        second = app.test_client()
        self._password_step(second, username)
        res = second.post("/login/2fa", data={"code": code})
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"not correct", res.data)

    def test_backup_code_works_once(self):
        username, totp, codes, _t = self._new_user_with_2fa()
        first = app.test_client()
        self._password_step(first, username)
        self.assertEqual(first.post("/login/2fa", data={"code": codes[0].lower()}).status_code, 302)
        self.assertEqual(first.get("/api/account").get_json()["two_factor"]["backup_codes_left"], 7)
        second = app.test_client()
        self._password_step(second, username)
        self.assertIn(b"not correct", second.post("/login/2fa", data={"code": codes[0]}).data)

    def test_lockout_after_too_many_wrong_codes(self):
        username, totp, _, _t = self._new_user_with_2fa()
        client = app.test_client()
        self._password_step(client, username)
        for _ in range(5):
            client.post("/login/2fa", data={"code": "000000"})
        res = client.post("/login/2fa", data={"code": totp.at(_t.time() + 30)})
        self.assertIn(b"Too many wrong codes", res.data)
        self.assertEqual(client.get("/api/my_tickets").status_code, 401)

    def test_pending_2fa_expires(self):
        username, totp, _, _t = self._new_user_with_2fa()
        client = app.test_client()
        self._password_step(client, username)
        with client.session_transaction() as sess:
            sess["pending_2fa_at"] = _t.time() - 301
        res = client.post("/login/2fa", data={"code": totp.at(_t.time() + 30)})
        self.assertIn(b"took too long", res.data)
        self.assertEqual(client.get("/api/my_tickets").status_code, 401)

    def test_disable_needs_password_and_code(self):
        username, totp, codes, _t = self._new_user_with_2fa()
        client = app.test_client()
        self._password_step(client, username)
        client.post("/login/2fa", data={"code": codes[1]})
        wrong_pw = client.post("/api/2fa/disable", data=json.dumps({"password": "nope", "code": codes[2]}),
                               content_type="application/json")
        self.assertEqual(wrong_pw.status_code, 400)
        wrong_code = client.post("/api/2fa/disable", data=json.dumps({"password": "secret12", "code": "000000"}),
                                 content_type="application/json")
        self.assertEqual(wrong_code.status_code, 400)
        ok = client.post("/api/2fa/disable", data=json.dumps({"password": "secret12", "code": codes[2]}),
                         content_type="application/json")
        self.assertEqual(ok.status_code, 200)
        self.assertFalse(ok.get_json()["two_factor"]["enabled"])
        # Back to password-only login
        fresh = app.test_client()
        res = fresh.post("/login", data={"username": username, "password": "secret12"})
        self.assertTrue(res.headers["Location"].endswith("/"))

    def test_new_backup_codes_replace_old_ones(self):
        username, totp, codes, _t = self._new_user_with_2fa()
        client = app.test_client()
        self._password_step(client, username)
        client.post("/login/2fa", data={"code": codes[0]})
        res = client.post("/api/2fa/backup_codes", data=json.dumps({"password": "secret12", "code": codes[1]}),
                          content_type="application/json").get_json()
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["two_factor"]["backup_codes_left"], 8)
        other = app.test_client()
        self._password_step(other, username)
        self.assertIn(b"not correct", other.post("/login/2fa", data={"code": codes[3]}).data, "Old codes must stop working")
        self.assertEqual(other.post("/login/2fa", data={"code": res["backup_codes"][0]}).status_code, 302)

    def test_old_database_gets_new_columns(self):
        import sqlite3
        path = os.path.join(_TEST_DB_DIR, "old_schema.db")
        conn = sqlite3.connect(path)
        conn.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL, last_login_at TEXT);
            CREATE TABLE login_history (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, username_attempted TEXT NOT NULL,
                success INTEGER NOT NULL, ip_address TEXT, user_agent TEXT, attempted_at TEXT NOT NULL);
            INSERT INTO users (username, full_name, password_hash, created_at) VALUES ('old', 'Old User', 'x', '2026-01-01T00:00:00');
        """)
        conn.commit(); conn.close()
        saved = os.environ["RAILPREDICT_DB"]
        os.environ["RAILPREDICT_DB"] = path
        try:
            db.init_db()
            user = db.get_user_by_username("old")
            self.assertEqual(user["totp_enabled"], 0)
            self.assertIn("totp_secret", user)
        finally:
            os.environ["RAILPREDICT_DB"] = saved

if __name__ == "__main__":
    unittest.main()
