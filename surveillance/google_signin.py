"""Sign in with Google.

The login page shows Google's own button (Google Identity Services). When someone picks their account, Google
hands the page a signed ID token, the page posts it to /api/login/google, and this module decides whether to
believe it. Nothing the browser says is trusted on its own: the token's signature is checked against Google's
published keys, and it must be addressed to this site's client id, come from Google, be unexpired, and carry an
email address Google has verified.

What the server keeps from it: Google's stable account id ("sub"), the email and the display name. No Google
password, access token or refresh token ever reaches this server; the only permission asked for is the basic
"who are you" (openid, email, profile), which is why the app can be published without Google's review.

Who becomes what (see /api/login/google in server.py)
    * a Google account already linked to a user signs in as that user, whatever their role;
    * otherwise, an account whose email an administrator entered (a police officer, say) is linked on first use;
    * anyone else gets a new driver account. A driver sees nothing until a plate is theirs: either an
      administrator verifies a plate they claim, or the owner registry lists their email against a plate.

Configuration: GOOGLE_CLIENT_ID in the server's environment. Without it the button is not shown and the endpoint
answers 404, so a deployment that has not set Google up behaves exactly as before.
"""

import os

ISSUERS = ("accounts.google.com", "https://accounts.google.com")
CLOCK_SKEW_SEC = 10


class GoogleSignInError(Exception):
    pass


def client_id():
    return os.environ.get("GOOGLE_CLIENT_ID", "").strip()


def _transport():
    # Imported here so the rest of the server (and its tests) run without google-auth installed.
    from google.auth.transport import requests as google_requests
    return google_requests.Request()


def verify(credential, audience):
    """{sub, email, name} from a Google ID token, or GoogleSignInError. `audience` is this site's client id."""
    if not audience:
        raise GoogleSignInError("Google sign-in is not set up on this server")
    if not credential or len(credential) > 8192:
        raise GoogleSignInError("Google did not confirm this sign-in")
    from google.oauth2 import id_token
    try:
        claims = id_token.verify_oauth2_token(credential, _transport(), audience,
                                              clock_skew_in_seconds=CLOCK_SKEW_SEC)
    except Exception as e:  # bad signature, wrong audience, expired, malformed, Google's keys unreachable
        raise GoogleSignInError("Google did not confirm this sign-in. Try again.") from e
    if claims.get("iss") not in ISSUERS or not claims.get("sub"):
        raise GoogleSignInError("Google did not confirm this sign-in. Try again.")
    email = (claims.get("email") or "").strip().lower()
    if not email or claims.get("email_verified") not in (True, "true"):
        raise GoogleSignInError("Your Google account's email address is not verified")
    return {"sub": str(claims["sub"]), "email": email, "name": " ".join((claims.get("name") or "").split())[:120]}
