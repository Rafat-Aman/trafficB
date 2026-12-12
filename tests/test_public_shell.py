"""The site is open to look at and locked for data and work.

Every page opens without signing in (an empty shell; web/authgate.js shows "Sign in to see this" and the sign-in
popup), while every /api/ route except the sign-in ones answers 401 to a visitor, before its handler runs, and is
never cached. Run: .venv/bin/python -m unittest tests.test_public_shell -v
"""

import re
import time
import unittest
from unittest import mock

from fastapi.routing import APIRoute

from tests.test_citation import ServerScratch
from surveillance import auth

PAGES = ("/", "/map", "/city", "/query", "/passed", "/storage", "/payments", "/portal")
STAFF_PAGES = ("/", "/map", "/city", "/query", "/passed", "/storage")


def filled(path):
    """A concrete URL for a route pattern: ids as 1, hex job ids as 32 zeros, file paths as x.jpg."""
    path = re.sub(r"\{job_id\}", "0" * 32, path)
    path = re.sub(r"\{[^}]*:path\}", "x.jpg", path)
    return re.sub(r"\{[^}]+\}", "1", path)


class PublicPagesTests(ServerScratch):
    def test_every_page_opens_signed_out_without_a_redirect(self):
        for page in PAGES:
            status, hdrs, body = self.call("GET", page)
            self.assertEqual(status, 200, page)
            self.assertEqual(hdrs.get("cache-control"), "no-store", page)
            self.assertIn(b"/static/authgate.js", body, page)

    def test_signed_out_pages_hold_no_data(self):
        self.case()
        for page in PAGES:
            body = self.call("GET", page)[2].decode()
            for secret in ("DHAKA METRO", "Farmgate", "Sgt Rahman", "Karim", "DK1234567"):
                self.assertNotIn(secret, body, f"{page} shows {secret!r} to a visitor")

    def test_the_dashboard_says_only_which_analysis_the_server_runs(self):
        body = self.call("GET", "/")[2].decode()
        self.assertRegex(body, r'<html lang="en" data-analysis="(local|runpod)">')

    def test_signed_in_people_still_land_where_they_belong(self):
        for page in STAFF_PAGES:
            self.assertEqual(self.call("GET", page, self.ctrl)[0], 200, page)
            drv = self.call("GET", page, self.drv)
            self.assertEqual((drv[0], drv[1].get("location")), (302, "/portal"), page)
        self.assertEqual(self.call("GET", "/portal", self.drv)[0], 200)
        self.assertEqual(self.call("GET", "/portal", self.ctrl)[1].get("location"), "/")
        self.assertEqual(self.call("GET", "/payments", self.ctrl)[1].get("location"), "/")     # admins only
        self.assertEqual(self.call("GET", "/payments", self.boss)[0], 200)

    def test_login_opens_the_popup_instead_of_a_page(self):
        status, hdrs, _ = self.call("GET", "/login")
        self.assertEqual((status, hdrs["location"]), (302, "/?signin=1"))
        self.assertEqual(self.call("GET", "/login", self.ctrl)[1]["location"], "/")
        self.assertEqual(self.call("GET", "/login", self.drv)[1]["location"], "/portal")

    def test_static_assets_and_privacy_are_public(self):
        for path in ("/static/authgate.js", "/static/app.css", "/static/i18n.js", "/privacy"):
            self.assertEqual(self.call("GET", path)[0], 200, path)

    def test_scripts_and_styles_are_checked_for_a_new_version_on_every_load(self):
        for path in ("/static/authgate.js", "/static/app.css"):
            self.assertEqual(self.call("GET", path)[1].get("cache-control"), "no-cache", path)


class VisitorPreviewTests(unittest.TestCase):
    """What a visitor sees behind the sign-in card (web/preview.js) is invented, asks the server for nothing, and
    cannot be reached with the keyboard or a screen reader."""

    WEB = __import__("pathlib").Path(__file__).resolve().parents[1] / "web"

    def test_the_preview_is_made_up_and_inert(self):
        src = (self.WEB / "preview.js").read_text()
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)                     # the rules in its comment may name them
        for banned in ("<a ", "<a>", "<button", "<input", "<select", "<textarea", "href", "tabindex", "onclick",
                       "fetch(", "XMLHttpRequest", "AuthGate", "/api/", "DHAKA", "METRO"):
            self.assertNotIn(banned, code, banned)
        self.assertIn("DEMO-XX", code)                                          # fake plates look fake
        app = (self.WEB / "app.js").read_text()
        visitor = app.split("function pageDashboardVisitor", 1)[1].split("\n  }\n", 1)[0]
        self.assertIn('aria-hidden="true" inert', visitor)
        self.assertNotIn("api(", visitor)                                       # nothing is fetched for it
        self.assertIn('src="/static/preview.js', (self.WEB / "index.html").read_text())


class ProtectedApiTests(ServerScratch):
    def protected_routes(self):
        """Every /api/ route and method of the app, except the sign-in ones and the GPU worker's signed links."""
        srv = self.srv

        def walk(routes):            # the feature modules' routers sit inside the app's route list as one entry each
            for r in routes:
                inner = getattr(r, "original_router", None)
                if inner is not None:
                    yield from walk(inner.routes)
                else:
                    yield r
        for route in walk(srv.app.routes):
            if not isinstance(route, APIRoute) or not route.path.startswith("/api/"):
                continue
            path = filled(route.path)
            if path in srv.PUBLIC_API or srv.GPU_SIGNED.match(path):
                continue
            for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
                yield method, path

    def test_every_protected_route_is_401_signed_out_and_not_cached(self):
        routes = list(self.protected_routes())
        self.assertGreater(len(routes), 140)          # the whole API (app and feature routers), not a sample
        for method, path in routes:
            status, hdrs, _ = self.call(method, path, body={} if method != "GET" else None)
            self.assertEqual(status, 401, f"{method} {path}")
            self.assertEqual(hdrs.get("cache-control"), "no-store", f"{method} {path}")

    def test_invalid_expired_and_forged_sessions_are_401(self):
        token = auth.new_token()
        self.store.add_session(auth.token_fingerprint(token), self.officer["user_id"], "controller", time.time() - 5)
        for cookie in ("tsid=not-a-real-token", f"tsid={token}", "tsid=", "tsid=" + "A" * 43):
            for path in ("/api/violations", "/api/cameras", "/api/meta", "/api/portal/violations"):
                self.assertEqual(self.call("GET", path, {"cookie": cookie})[0], 401, f"{cookie[:20]} {path}")

    def test_nothing_runs_before_the_session_is_checked(self):
        """A visitor's analysis request, question or review never reaches the code that would do the work."""
        srv = self.srv
        with mock.patch.object(srv.gpu_jobs, "register_job") as job, \
             mock.patch.object(srv.store, "review") as review, \
             mock.patch.object(srv.store, "violations") as listing:
            self.assertEqual(self.call("POST", "/api/gpu/jobs")[0], 401)
            self.assertEqual(self.call("POST", "/api/query", body={"q": "how many buses"})[0], 401)
            self.assertEqual(self.call("PATCH", "/api/violations/1", body={"status": "confirmed"})[0], 401)
            self.assertEqual(self.call("GET", "/api/violations")[0], 401)
        job.assert_not_called()
        review.assert_not_called()
        listing.assert_not_called()

    def test_roles_are_403_not_401(self):
        self.assertEqual(self.call("GET", "/api/violations", self.drv)[0], 403)            # driver on staff data
        self.assertEqual(self.call("POST", "/api/gpu/jobs", self.ctrl)[0], 403)              # police cannot analyse
        self.assertEqual(self.call("GET", "/api/users", self.ctrl)[0], 403)                  # accounts: admin only
        self.assertEqual(self.call("GET", "/api/violations", self.ctrl)[0], 200)
        self.assertEqual(self.call("GET", "/api/portal/violations", self.drv)[0], 200)
        self.assertEqual(self.call("GET", "/api/portal/violations", self.ctrl)[0], 403)      # drivers only

    def test_a_visitor_is_told_only_that_nobody_is_signed_in(self):
        status, hdrs, body = self.call("GET", "/api/me")
        self.assertEqual((status, body), (200, b'{"signed_in":false}'))
        self.assertEqual(hdrs.get("cache-control"), "no-store")

    def test_no_published_api_description(self):
        for path in ("/docs", "/redoc", "/openapi.json"):
            self.assertEqual(self.call("GET", path)[0], 404, path)

    def test_a_path_with_a_control_character_is_refused_not_routed(self):
        # request.url.path drops tab / CR / LF: "/api/m\ne" would have looked like the public /api/me to the guard
        for path in ("/api/m\ne", "/api/m\te", "/api/m\re", "/api/violations\n", "/api/\x7fme"):
            status, hdrs, _ = self.call("GET", path)
            self.assertEqual(status, 400, repr(path))
            self.assertEqual(hdrs.get("cache-control"), "no-store", repr(path))

    def test_the_landing_map_is_public_but_holds_no_vehicles(self):
        for path in ("/api/landing/sites", "/api/landing/map-config"):
            status, hdrs, body = self.call("GET", path)
            self.assertEqual(status, 200, path)
            self.assertEqual(hdrs.get("cache-control"), "no-store", path)
            for word in (b"plate", b"vehicles", b"thumbs", b"segments"):
                self.assertNotIn(word, body, f"{path} sends {word!r} to a visitor")

    def test_the_landing_map_falls_back_to_openstreetmap_after_the_months_google_loads(self):
        from datetime import datetime
        from surveillance import api_map
        api_map.ensure_schema(self.store)
        june, july = datetime(2026, 6, 15), datetime(2026, 7, 1)
        self.assertEqual([api_map.count_landing_load(self.store, 3, june) for _ in range(5)], [1, 2, 3, None, None])
        self.assertEqual(api_map.landing_loads(self.store, june), 3)          # refused loads are not counted
        self.assertEqual(api_map.count_landing_load(self.store, 3, july), 1)  # a new month starts again
        self.assertEqual(api_map.landing_cap({"LANDING_GOOGLE_MAP_LOADS": "250"}), 250)
        self.assertEqual(api_map.landing_cap({}), 0)
        self.assertEqual(api_map.landing_cap({"LANDING_GOOGLE_MAP_LOADS": "lots"}), 0)

    def test_the_public_landing_map_hands_out_no_google_key_unless_turned_on(self):
        from surveillance import api_map
        api_map.ensure_schema(self.store)
        key = {"GOOGLE_MAPS_BROWSER_KEY": "AIza" + "x" * 35}
        self.assertIsNone(api_map.landing_google_key(self.store, key))                 # default: OpenStreetMap
        self.assertIsNone(api_map.landing_google_key(self.store, {**key, "LANDING_GOOGLE_MAP_LOADS": "0"}))
        on = {**key, "LANDING_GOOGLE_MAP_LOADS": "2"}
        self.assertEqual([api_map.landing_google_key(self.store, on) for _ in range(3)], [key["GOOGLE_MAPS_BROWSER_KEY"]] * 2 + [None])
        self.assertIsNone(api_map.landing_google_key(self.store, {"LANDING_GOOGLE_MAP_LOADS": "5"}))   # no key set

    def test_signed_in_answers_are_not_cached_either(self):
        hdrs = self.call("GET", "/api/violations", self.ctrl)[1]
        self.assertEqual(hdrs.get("cache-control"), "no-store")


class LogoutTests(ServerScratch):
    def test_logout_ends_the_session_and_clears_the_cache(self):
        self.assertEqual(self.call("GET", "/api/violations", self.ctrl)[0], 200)
        status, hdrs, _ = self.call("POST", "/api/logout", self.ctrl)
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("clear-site-data"), '"cache"')
        self.assertIn("tsid=", hdrs.get("set-cookie", ""))
        for path in ("/api/violations", "/api/me/password", "/api/cameras"):
            self.assertEqual(self.call("GET", path, self.ctrl)[0], 401, path)
        self.assertEqual(self.call("GET", "/api/me", self.ctrl)[2], b'{"signed_in":false}')
        self.assertEqual(self.call("GET", "/media/evidence/x.jpg", self.ctrl)[0], 401)


class ProtectedPagesTests(ServerScratch):
    def test_a_notice_is_a_sign_in_prompt_for_a_visitor(self):
        vid = self.case()
        status, hdrs, body = self.call("GET", f"/notice/{vid}")
        self.assertEqual(status, 401)
        self.assertEqual(hdrs.get("cache-control"), "no-store")
        self.assertIn(b"/static/authgate.js", body)
        for secret in (b"DHAKA METRO", b"Farmgate", b"/media/"):
            self.assertNotIn(secret, body)
        self.assertEqual(self.call("GET", f"/notice/{vid}", self.drv)[1]["location"], "/portal")
        self.assertEqual(self.call("GET", f"/notice/{vid}", self.ctrl)[0], 200)

    def test_a_run_report_is_a_sign_in_prompt_and_its_files_401(self):
        job = "0" * 32
        status, _, body = self.call("GET", f"/runs/{job}/report/")
        self.assertEqual(status, 401)
        self.assertIn(b"/static/authgate.js", body)
        self.assertEqual(self.call("GET", f"/runs/{job}/report/index.html")[0], 401)
        status, _, body = self.call("GET", f"/runs/{job}/render/clip.mp4")
        self.assertEqual((status, body), (401, b'{"detail":"Sign in to continue"}'))
        self.assertEqual(self.call("GET", f"/runs/{job}/report/index.html", self.drv)[0], 403)
        self.assertEqual(self.call("GET", f"/runs/{job}/report/index.html", self.ctrl)[0], 404)    # no such run

    def test_evidence_needs_staff(self):
        vid = self.case()
        path = "/media/" + self.store.violation(vid)["snapshot"]
        self.assertEqual(self.call("GET", path)[0], 401)
        self.assertEqual(self.call("GET", path, self.drv)[0], 403)
        self.assertEqual(self.call("GET", path, self.ctrl)[0], 200)


if __name__ == "__main__":
    unittest.main()
