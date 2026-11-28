"""The sign-in lock (surveillance/access_policy.py): which methods are on, who may sign in and as what, and that with
no setting at all the site behaves exactly as it always did.

The addresses used here are invented; no real address belongs in the repository.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import test_citation as tc  # noqa: E402
from surveillance import access_policy as ap  # noqa: E402
from surveillance import google_signin, webauth  # noqa: E402

KEYS = ("LOGIN_METHODS", "SITE_ADMIN_EMAILS", "SITE_POLICE_EMAILS", "SITE_DRIVER_EMAILS")
CLIENT = "123-test.apps.googleusercontent.com"


def lock(**settings):
    """Patch the environment so only `settings` of the lock's variables are set."""
    cleaned = {k: v for k, v in os.environ.items() if k not in KEYS}
    return mock.patch.dict(os.environ, {**cleaned, **settings}, clear=True)


class PolicyUnitTests(unittest.TestCase):
    def test_with_nothing_set_nothing_changes(self):
        with lock():
            self.assertEqual(ap.login_methods(), {"password", "otp", "google"})
            self.assertTrue(ap.is_open())
            self.assertEqual(ap.pinned_role("anyone@example.com"), "driver")
            self.assertTrue(ap.may_sign_in("anyone@example.com"))
            self.assertTrue(ap.session_allowed("", "admin"))                  # a password admin
            self.assertTrue(ap.session_allowed("", "driver"))                 # a licence + code driver
            self.assertTrue(ap.session_allowed("a@example.com", "controller"))

    def test_login_methods_are_a_list_and_a_typo_never_turns_one_on(self):
        with lock(LOGIN_METHODS="google"):
            self.assertEqual(ap.login_methods(), {"google"})
        with lock(LOGIN_METHODS=" Google , otp "):
            self.assertEqual(ap.login_methods(), {"google", "otp"})
        with lock(LOGIN_METHODS="google,telepathy"):
            self.assertEqual(ap.login_methods(), {"google"})
        with lock(LOGIN_METHODS="gogle"):
            self.assertEqual(ap.login_methods(), set())                       # fails shut

    def test_listed_addresses_get_their_role_whatever_the_case(self):
        with lock(SITE_ADMIN_EMAILS="Boss@Example.com", SITE_POLICE_EMAILS="cop@example.com, cop2@example.com",
                  SITE_DRIVER_EMAILS="driver@example.com"):
            self.assertEqual(ap.pinned_role("boss@example.com"), "admin")
            self.assertEqual(ap.pinned_role(" COP2@example.com "), "controller")
            self.assertEqual(ap.pinned_role("driver@example.com"), "driver")

    def test_an_unlisted_address_is_refused_once_the_driver_list_is_closed(self):
        with lock(SITE_ADMIN_EMAILS="boss@example.com", SITE_DRIVER_EMAILS="driver@example.com"):
            self.assertIsNone(ap.pinned_role("stranger@example.com"))
            self.assertFalse(ap.may_sign_in("stranger@example.com"))
            self.assertFalse(ap.is_open())

    def test_a_star_lets_anyone_in_as_a_driver_but_never_as_staff(self):
        with lock(SITE_ADMIN_EMAILS="boss@example.com", SITE_DRIVER_EMAILS="*"):
            self.assertEqual(ap.pinned_role("stranger@example.com"), "driver")
            self.assertEqual(ap.pinned_role("boss@example.com"), "admin")
            self.assertIsNone(ap.explicit_role("stranger@example.com"))        # the wildcard pins nobody
        with lock(SITE_ADMIN_EMAILS="*"):
            self.assertIsNone(ap.explicit_role("stranger@example.com"))        # a star among staff means nothing

    def test_an_address_on_two_lists_gets_the_stronger_role(self):
        with lock(SITE_ADMIN_EMAILS="x@example.com", SITE_POLICE_EMAILS="x@example.com",
                  SITE_DRIVER_EMAILS="x@example.com"):
            self.assertEqual(ap.explicit_role("x@example.com"), "admin")

    def test_no_address_never_signs_in(self):
        with lock(SITE_DRIVER_EMAILS="*"):
            self.assertIsNone(ap.pinned_role(""))
            self.assertIsNone(ap.pinned_role(None))

    def test_sessions_follow_the_lists(self):
        with lock(SITE_ADMIN_EMAILS="boss@example.com", SITE_POLICE_EMAILS="cop@example.com",
                  SITE_DRIVER_EMAILS="driver@example.com"):
            self.assertTrue(ap.session_allowed("boss@example.com", "admin"))
            self.assertFalse(ap.session_allowed("boss@example.com", "driver"))   # role no longer matches the pin
            self.assertFalse(ap.session_allowed("cop@example.com", "admin"))
            self.assertTrue(ap.session_allowed("driver@example.com", "driver"))
            self.assertFalse(ap.session_allowed("gone@example.com", "driver"))   # no longer listed
            self.assertFalse(ap.session_allowed("gone@example.com", "controller"))

    def test_an_account_with_no_email_is_judged_by_the_method_it_uses(self):
        with lock(LOGIN_METHODS="google"):
            self.assertFalse(ap.session_allowed("", "admin"))
            self.assertFalse(ap.session_allowed("", "driver"))
            self.assertTrue(ap.session_allowed("a@example.com", "driver"))
        with lock(LOGIN_METHODS="password", SITE_ADMIN_EMAILS="boss@example.com"):
            self.assertTrue(ap.session_allowed("", "admin"))
            self.assertFalse(ap.session_allowed("", "driver"))                   # one-time codes are off


class StartupTests(tc.StoreScratch):
    def test_missing_pinned_accounts_are_created_without_passwords(self):
        with lock(SITE_ADMIN_EMAILS="rahim.uddin@example.com", SITE_POLICE_EMAILS="cop@example.com",
                  SITE_DRIVER_EMAILS="the_driver@example.com"):
            self.assertEqual(ap.ensure_pinned_accounts(self.store, log=lambda *_: None), 3)
        got = {u["email"]: u for u in self.store.users()}
        self.assertEqual(got["rahim.uddin@example.com"]["role"], "admin")
        self.assertEqual(got["rahim.uddin@example.com"]["name"], "Rahim Uddin")
        self.assertEqual(got["cop@example.com"]["role"], "controller")
        self.assertEqual(got["the_driver@example.com"]["role"], "driver")
        row = self.store.user_by_email("cop@example.com")
        self.assertIsNone(row["password_hash"])
        self.assertIsNone(row["google_sub"])                                      # the first Google sign-in links it

    def test_running_it_twice_changes_nothing(self):
        with lock(SITE_ADMIN_EMAILS="boss@example.com"):
            ap.ensure_pinned_accounts(self.store, log=lambda *_: None)
            before = self.store.count_users()
            self.assertEqual(ap.ensure_pinned_accounts(self.store, log=lambda *_: None), 0)
        self.assertEqual(self.store.count_users(), before)

    def test_an_account_with_the_wrong_role_is_corrected_audited_and_signed_out(self):
        uid = self.store.add_user("driver", "Sneaky", email="boss@example.com")
        self.store.add_session("fp", uid, "driver", 9e12)
        with lock(SITE_ADMIN_EMAILS="boss@example.com"):
            self.assertEqual(ap.ensure_pinned_accounts(self.store, log=lambda *_: None), 1)
        self.assertEqual(self.store.user(uid)["role"], "admin")
        self.assertIsNone(self.store.session("fp"))
        self.assertTrue(any(a["action"] == "user.role.pinned" and str(a["object_id"]) == str(uid)
                            for a in self.store.audit_trail()))

    def test_nothing_is_created_when_no_address_is_listed(self):
        before = self.store.count_users()
        with lock():
            self.assertEqual(ap.ensure_pinned_accounts(self.store, log=lambda *_: None), 0)
        self.assertEqual(self.store.count_users(), before)

    def test_the_bootstrap_password_admin_is_skipped_when_passwords_are_off(self):
        empty = tc.Store(self.root / "empty.db")
        self.addCleanup(empty.db.close)
        with lock(LOGIN_METHODS="google"):
            self.assertIsNone(webauth.ensure_admin(empty, log=lambda *_: None))
        self.assertEqual(empty.count_users("admin"), 0)
        with lock():
            self.assertEqual(webauth.ensure_admin(empty, log=lambda *_: None), "admin")
        self.assertEqual(empty.count_users("admin"), 1)


class LockedSiteTests(tc.ServerScratch):
    """The real routes with the lock on."""

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.dict(os.environ, {"GOOGLE_CLIENT_ID": CLIENT}),
                      mock.patch.object(google_signin, "verify", side_effect=lambda cred, aud: dict(self.who))):
            patch.start()
            self.addCleanup(patch.stop)
        self.who = {"sub": "g-1", "email": "rahim@example.com", "name": "Rahim Uddin"}
        self.srv.auth_mod.by_address.clear("203.0.113.9")

    def google(self):
        status, headers, body = self.call("POST", "/api/login/google", None, {"credential": "token"})
        return status, headers, json.loads(body)

    def test_the_options_list_the_methods_and_say_when_it_is_invite_only(self):
        with lock(LOGIN_METHODS="google", SITE_ADMIN_EMAILS="boss@example.com"):
            _, body = self.get_json("/api/login/options", None)
        self.assertEqual((body["methods"], body["invite_only"], body["google_client_id"]), (["google"], True, CLIENT))
        with lock():
            _, body = self.get_json("/api/login/options", None)
        self.assertEqual((body["methods"], body["invite_only"]), (["google", "otp", "password"], False))

    def test_password_and_code_routes_answer_403_when_they_are_off(self):
        with lock(LOGIN_METHODS="google"):
            for path, body in (("/api/login", {"username": "boss", "password": "x"}),
                               ("/api/login/code", {"licence_no": "DK1234567"}),
                               ("/api/login/verify", {"licence_no": "DK1234567", "code": "123456"})):
                status, _, out = self.call("POST", path, None, body)
                self.assertEqual((status, json.loads(out)["detail"]), (403, "This sign-in method is turned off"), path)

    def test_google_answers_403_when_google_is_off(self):
        with lock(LOGIN_METHODS="password"):
            self.assertEqual(self.google()[0], 403)

    def test_an_unlisted_google_account_is_refused_and_gets_no_account(self):
        with lock(LOGIN_METHODS="google", SITE_ADMIN_EMAILS="boss@example.com", SITE_DRIVER_EMAILS="d@example.com"):
            status, headers, body = self.google()
        self.assertEqual((status, body["detail"]), (403, "This site is invite-only for now"))
        self.assertNotIn("tsid=", headers.get("set-cookie", ""))
        self.assertIsNone(self.store.user_by_email("rahim@example.com"))

    def test_each_pinned_account_signs_in_with_its_role(self):
        with lock(LOGIN_METHODS="google", SITE_ADMIN_EMAILS="boss@example.com", SITE_POLICE_EMAILS="cop@example.com",
                  SITE_DRIVER_EMAILS="d@example.com"):
            for n, (email, role) in enumerate((("boss@example.com", "admin"), ("cop@example.com", "controller"),
                                               ("d@example.com", "driver"))):
                self.who = {"sub": f"g-{n}", "email": email, "name": "X"}
                status, headers, body = self.google()
                self.assertEqual((status, body["role"]), (200, role), email)
                cookie = {"cookie": headers["set-cookie"].split(";")[0]}
                self.assertEqual(self.call("GET", "/api/me", cookie)[0], 200)

    def test_a_pinned_staff_address_that_was_a_driver_is_corrected_at_sign_in(self):
        uid = self.store.add_user("driver", "Was driver", email="cop@example.com")
        self.who = {"sub": "g-9", "email": "cop@example.com", "name": "Cop"}
        with lock(SITE_POLICE_EMAILS="cop@example.com"):
            status, _, body = self.google()
        self.assertEqual((status, body["id"], body["role"]), (200, uid, "controller"))
        self.assertEqual(self.store.user(uid)["role"], "controller")

    def test_an_open_driver_list_lets_a_stranger_in_as_a_driver_only(self):
        with lock(LOGIN_METHODS="google", SITE_ADMIN_EMAILS="boss@example.com", SITE_DRIVER_EMAILS="*"):
            status, _, body = self.google()
        self.assertEqual((status, body["role"]), (200, "driver"))

    def test_a_session_stops_working_when_its_account_leaves_the_list(self):
        with lock(LOGIN_METHODS="google", SITE_ADMIN_EMAILS="boss@example.com", SITE_DRIVER_EMAILS="d@example.com"):
            self.who = {"sub": "g-5", "email": "d@example.com", "name": "D"}
            cookie = {"cookie": self.google()[1]["set-cookie"].split(";")[0]}
            self.assertEqual(self.call("GET", "/api/portal/violations", cookie)[0], 200)
        with lock(LOGIN_METHODS="google", SITE_ADMIN_EMAILS="boss@example.com", SITE_DRIVER_EMAILS="e@example.com"):
            self.assertEqual(self.call("GET", "/api/portal/violations", cookie)[0], 401)

    def test_password_sessions_stop_when_passwords_are_turned_off(self):
        self.assertEqual(self.call("GET", "/api/users", self.boss)[0], 200)
        with lock(LOGIN_METHODS="google"):
            self.assertEqual(self.call("GET", "/api/users", self.boss)[0], 401)

    def test_a_pinned_role_cannot_be_changed_through_the_accounts_page(self):
        uid = self.store.add_user("controller", "Cop", email="cop@example.com")
        with lock(SITE_POLICE_EMAILS="cop@example.com"):
            status, _, out = self.call("PATCH", f"/api/users/{uid}", self.boss, {"role": "admin"})
            self.assertEqual(status, 409, out)
            status, _, out = self.call("PATCH", f"/api/users/{uid}", self.boss, {"email": "other@example.com"})
            self.assertEqual(status, 409, out)
            status, _, out = self.call("POST", "/api/users", self.boss,
                                       {"role": "admin", "email": "cop@example.com", "name": "Again"})
            self.assertEqual(status, 409, out)
            self.assertEqual(self.call("PATCH", f"/api/users/{uid}", self.boss, {"name": "Sergeant"})[0], 200)
        self.assertEqual(self.store.user(uid)["role"], "controller")

    def test_without_a_lock_the_accounts_page_works_as_before(self):
        uid = self.store.add_user("controller", "Cop", email="cop@example.com")
        with lock():
            self.assertEqual(self.call("PATCH", f"/api/users/{uid}", self.boss, {"email": "new@example.com"})[0], 200)
        self.assertEqual(self.store.user(uid)["email"], "new@example.com")


if __name__ == "__main__":
    unittest.main()
