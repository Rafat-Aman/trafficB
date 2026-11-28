"""Sign in with Google: who a verified Google identity becomes, and what it can never become.

Google's token check itself is replaced by a stub here (it needs Google's live keys); what is pinned is everything
the server decides after it: new people become drivers and nothing more, an administrator-entered email is the only
way into a staff role, a recycled email cannot take over an account, disabled accounts stay out, and the endpoint
does not exist until the server has a client id.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import test_citation as tc  # noqa: E402
from surveillance import google_signin, registry  # noqa: E402

CLIENT = "123-test.apps.googleusercontent.com"


def identity(sub="g-1", email="rahim@gmail.com", name="Rahim Uddin"):
    return {"sub": sub, "email": email, "name": name}


class GoogleSignInTests(tc.ServerScratch):
    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, {"GOOGLE_CLIENT_ID": CLIENT})
        env.start()
        self.addCleanup(env.stop)
        self.who = identity()
        verify = mock.patch.object(google_signin, "verify", side_effect=lambda cred, aud: self._verify(cred, aud))
        verify.start()
        self.addCleanup(verify.stop)
        self.srv.auth_mod.by_address.clear("203.0.113.9")

    def _verify(self, credential, audience):
        self.assertEqual(audience, CLIENT)
        if credential == "forged":
            raise google_signin.GoogleSignInError("Google did not confirm this sign-in. Try again.")
        return dict(self.who)

    def google(self, credential="token"):
        status, headers, body = self.call("POST", "/api/login/google", None, {"credential": credential})
        return status, headers, json.loads(body)

    def test_the_options_say_which_client_id_to_use(self):
        status, body = self.get_json("/api/login/options", None)
        self.assertEqual((status, body["google_client_id"]), (200, CLIENT))

    def test_a_new_person_becomes_a_driver_and_gets_a_session(self):
        status, headers, body = self.google()
        self.assertEqual((status, body["role"], body["name"]), (200, "driver", "Rahim Uddin"))
        self.assertIn("tsid=", headers.get("set-cookie", ""))
        u = self.store.user(body["id"])
        self.assertEqual((u["email"], u["google_sub"], u["licence_no"]), ("rahim@gmail.com", "g-1", None))

    def test_signing_in_again_is_the_same_account(self):
        first = self.google()[2]["id"]
        self.assertEqual(self.google()[2]["id"], first)
        self.assertEqual(sum(1 for u in self.store.users() if u["email"] == "rahim@gmail.com"), 1)

    def test_a_new_google_driver_reaches_only_the_portal(self):
        cookie = self.google()[1]["set-cookie"].split(";")[0]
        self.assertEqual(self.call("GET", "/api/portal/violations", {"cookie": cookie})[0], 200)
        self.assertEqual(self.call("GET", "/api/violations", {"cookie": cookie})[0], 403)
        self.assertEqual(self.call("GET", "/api/users", {"cookie": cookie})[0], 403)

    def test_an_email_the_admin_gave_a_police_officer_signs_in_as_that_officer(self):
        self.store.update_user(self.officer["user_id"], email="rahman.police@gmail.com")
        self.who = identity(sub="g-77", email="rahman.police@gmail.com")
        status, _, body = self.google()
        self.assertEqual((status, body["id"], body["role"]), (200, self.officer["user_id"], "controller"))
        self.assertEqual(self.store.user(self.officer["user_id"])["google_sub"], "g-77")

    def test_a_recycled_email_cannot_take_over_a_linked_account(self):
        self.store.update_user(self.officer["user_id"], email="rahman.police@gmail.com", google_sub="g-77")
        self.who = identity(sub="g-someone-else", email="rahman.police@gmail.com")
        self.assertEqual(self.google()[0], 409)

    def test_a_disabled_account_stays_out(self):
        uid = self.google()[2]["id"]
        self.store.update_user(uid, active=0)
        self.assertEqual(self.google()[0], 403)

    def test_a_disabled_staff_email_is_neither_linked_nor_turned_into_a_driver(self):
        self.store.update_user(self.officer["user_id"], email="gone@gmail.com", active=0)
        self.who = identity(sub="g-9", email="gone@gmail.com")
        self.assertEqual(self.google()[0], 403)
        self.assertIsNone(self.store.user(self.officer["user_id"])["google_sub"])
        self.assertIsNone(self.store.user_by_google("g-9"))

    def test_a_token_google_does_not_vouch_for_is_refused(self):
        self.assertEqual(self.google("forged")[0], 401)

    def test_without_a_client_id_there_is_no_google_sign_in(self):
        with mock.patch.dict(os.environ, {"GOOGLE_CLIENT_ID": ""}):
            self.assertEqual(self.get_json("/api/login/options", None)[1]["google_client_id"], "")
            self.assertEqual(self.google()[0], 404)

    def test_a_changed_google_address_follows_the_account(self):
        uid = self.google()[2]["id"]
        self.who = identity(email="rahim.new@gmail.com")
        self.assertEqual(self.google()[2]["id"], uid)
        self.assertEqual(self.store.user(uid)["email"], "rahim.new@gmail.com")

    def test_registry_plates_with_the_google_email_belong_to_the_driver(self):
        registry.ensure_schema(self.store)
        registry.save(self.store, self.admin, {"plate": "DHAKA METRO-KA 11-2222", "email": "Rahim@Gmail.com"})
        cookie = self.google()[1]["set-cookie"].split(";")[0]
        user = self.srv.sessions.resolve(cookie.split("=", 1)[1])      # what the portal sees for this session
        self.assertEqual(user["email"], "rahim@gmail.com")
        self.assertIn("DHAKAMETROKA112222", registry.driver_plate_keys(self.store, user))
        uid = user["user_id"]
        stranger = {"user_id": uid, "email": "someone@gmail.com", "licence_no": None}
        self.assertNotIn("DHAKAMETROKA112222", registry.driver_plate_keys(self.store, stranger))


class AdminEmailTests(tc.ServerScratch):
    def test_staff_can_be_created_with_only_a_google_email(self):
        status, body = self.post_json("/api/users", self.boss, {"role": "controller", "name": "Sgt Karim",
                                                                 "email": "Karim@Gmail.com"})
        self.assertEqual((status, body["email"], body["username"]), (200, "karim@gmail.com", None))

    def test_an_email_can_belong_to_only_one_account(self):
        self.post_json("/api/users", self.boss, {"role": "controller", "email": "a@gmail.com"})
        status, _ = self.post_json("/api/users", self.boss, {"role": "admin", "email": "a@gmail.com"})
        self.assertEqual(status, 409)

    def test_a_bad_email_is_refused(self):
        status, _ = self.post_json("/api/users", self.boss, {"role": "controller", "email": "not an email"})
        self.assertEqual(status, 400)

    def test_changing_the_email_unlinks_google_and_ends_sessions(self):
        uid = self.officer["user_id"]
        self.store.update_user(uid, email="old@gmail.com", google_sub="g-old")
        status, _, _ = self.call("PATCH", f"/api/users/{uid}", self.boss, {"email": "new@gmail.com"})
        self.assertEqual(status, 200)
        u = self.store.user(uid)
        self.assertEqual((u["email"], u["google_sub"]), ("new@gmail.com", None))
        self.assertEqual(self.call("GET", "/api/violations", self.ctrl)[0], 401)

    def test_police_cannot_set_emails(self):
        status, _, _ = self.call("PATCH", f"/api/users/{self.admin['user_id']}", self.ctrl, {"email": "x@gmail.com"})
        self.assertEqual(status, 403)


class PrivacyPageTests(tc.ServerScratch):
    def test_the_privacy_page_is_public_and_names_the_contact(self):
        with mock.patch.dict(os.environ, {"PRIVACY_CONTACT": "team@example.org"}):
            status, _, body = self.call("GET", "/privacy")
        self.assertEqual(status, 200)
        self.assertIn(b"mailto:team@example.org", body)
        self.assertNotIn(b"{{contact}}", body)


class VerifyTests(unittest.TestCase):
    """The real google_signin.verify, with Google's library answering in place of the network."""

    def claims(self, **over):
        c = {"iss": "https://accounts.google.com", "sub": "42", "email": "A@Gmail.com", "email_verified": True,
             "name": "  Ayesha   Khan "}
        c.update(over)
        return c

    def run_verify(self, claims=None, error=None):
        from google.oauth2 import id_token
        with mock.patch.object(google_signin, "_transport", return_value=object()), \
             mock.patch.object(id_token, "verify_oauth2_token", side_effect=error, return_value=claims):
            return google_signin.verify("header.payload.sig", CLIENT)

    def test_good_claims_are_normalised(self):
        self.assertEqual(self.run_verify(self.claims()), {"sub": "42", "email": "a@gmail.com", "name": "Ayesha Khan"})

    def test_an_unverified_email_is_refused(self):
        with self.assertRaises(google_signin.GoogleSignInError):
            self.run_verify(self.claims(email_verified=False))

    def test_a_foreign_issuer_is_refused(self):
        with self.assertRaises(google_signin.GoogleSignInError):
            self.run_verify(self.claims(iss="https://evil.example"))

    def test_a_library_rejection_becomes_a_refusal(self):
        with self.assertRaises(google_signin.GoogleSignInError):
            self.run_verify(error=ValueError("Token expired"))

    def test_no_client_id_means_nothing_is_verified(self):
        with self.assertRaises(google_signin.GoogleSignInError):
            google_signin.verify("x", "")


if __name__ == "__main__":
    unittest.main()
