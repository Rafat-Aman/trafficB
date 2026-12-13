"""Who may sign in, and as what - the lock on the live site (docs/fieldtest/GPU_SERVICE.md section 2).

The public site is invite-only for now: Google sign-in is the only way in, and three accounts are fixed in the
server's private settings file (never in the repository): an administrator, a police officer (role `controller`)
and a driver. Later the driver list becomes "anyone" with a `*`.

Everything here reads the environment when it is asked, not at import, so a test (or a restarted service) sees the
current settings:

    LOGIN_METHODS        comma list of password, otp, google. Unset = all three (a laptop behaves as it always did).
    SITE_ADMIN_EMAILS    Google accounts that are administrators.
    SITE_POLICE_EMAILS   Google accounts that are police (role `controller`).
    SITE_DRIVER_EMAILS   Google accounts that may sign in as drivers; `*` (or unset) means any Google account.

With none of those set nothing changes: every method is on, anyone who signs in with Google becomes a driver, and
no session is turned away. The moment any of them is set, an address that is not on a list is refused ("invite-only
for now"), and a session whose account no longer matches the lists stops working at its next request.

Roles are decided by the address, not by the database: a listed address always has the listed role (an account
that held another role is corrected at start-up and the correction is written to the audit log), and nobody can
change it from the accounts page.

Invitations: an administrator can also let administrators, traffic police and drivers in from the accounts page, by
Google address only (no username, no password). Those addresses live in the database (`site_invites`, managed by
server.py) and are merged in here: an invited address is pinned to its invited role exactly like a listed one. The
server's own lists stay authoritative: an address they name keeps their role, whatever the invitation says, and
cannot be invited, changed or removed from the page. An administrator cannot change or withdraw their own
invitation, so nobody locks themselves out from the page.
"""

import os
import sqlite3

from .auth import ADMIN, CONTROLLER, DRIVER

ALL_METHODS = ("password", "otp", "google")
WILDCARD = "*"
REFUSED = "This site is invite-only for now"
METHOD_OFF = "This sign-in method is turned off"
INVITE_ROLES = (ADMIN, CONTROLLER, DRIVER)

# Where invitations are read from: a function returning the Store whose `site_invites` count (server.py sets it, so a
# test that swaps the server's store is obeyed). None: no invitations at all.
_invite_store = None


def use_invites(get_store):
    global _invite_store
    _invite_store = get_store


def invited_roles():
    """{email: role} of the administrator's invitations (the database half of the access list)."""
    store = _invite_store() if _invite_store else None
    if store is None:
        return {}
    try:
        return {r["email"]: r["role"] for r in store.invites() if r["role"] in INVITE_ROLES}
    except sqlite3.Error:                 # a database without the table, or busy: nobody is invited, never an error
        return {}


def _list(name):
    """The lower-cased, trimmed, non-empty entries of a comma-separated setting."""
    return [p.strip().lower() for p in os.environ.get(name, "").replace(";", ",").split(",") if p.strip()]


def login_methods():
    """The sign-in methods that are turned on. Unset or blank = all three; an unknown word is ignored, so a
    typo can turn a method off but never on."""
    asked = _list("LOGIN_METHODS")
    return set(ALL_METHODS) if not asked else {m for m in asked if m in ALL_METHODS}


def method_on(name):
    return name in login_methods()


def admin_emails():
    return {e for e in _list("SITE_ADMIN_EMAILS") if e != WILDCARD}


def police_emails():
    return {e for e in _list("SITE_POLICE_EMAILS") if e != WILDCARD}


def driver_emails():
    """The listed driver addresses (the wildcard is not an address; see drivers_open)."""
    return {e for e in _list("SITE_DRIVER_EMAILS") if e != WILDCARD}


def drivers_open():
    """True when any Google account may sign in as a driver: the setting is unset, or contains `*`."""
    listed = _list("SITE_DRIVER_EMAILS")
    return not listed or WILDCARD in listed


def is_open():
    """True when no lock is configured at all: today's behaviour, nothing is checked."""
    return not admin_emails() and not police_emails() and drivers_open()


def _norm(email):
    return (email or "").strip().lower()


def env_role(email):
    """The role the server's own lists pin an address to (never by the wildcard), or None. If an address appears on
    two lists the stronger role wins, so a typo cannot demote the administrator."""
    email = _norm(email)
    if not email:
        return None
    if email in admin_emails():
        return ADMIN
    if email in police_emails():
        return CONTROLLER
    if email in driver_emails():
        return DRIVER
    return None


def explicit_role(email):
    """The role an address is pinned to by name: the server's lists first (they win), then the invitations."""
    email = _norm(email)
    if not email:
        return None
    return env_role(email) or invited_roles().get(email)


def pinned_role(email):
    """admin / controller / driver for an address that may sign in, else None. A driver is an address that is
    listed, or any address while the driver list is open."""
    email = _norm(email)
    if not email:
        return None
    return explicit_role(email) or (DRIVER if drivers_open() else None)


def may_sign_in(email):
    return pinned_role(email) is not None


def session_allowed(email, role, staff_password=False):
    """Whether a session for this account may carry on. `staff_password` is True for an account that signs in
    with a username (an account with no email at all can only be judged by the method it uses)."""
    email = _norm(email)
    if not email:
        if not login_methods():
            return False
        if staff_password or role in (ADMIN, CONTROLLER):
            return method_on("password")
        return method_on("otp")
    if is_open():
        return True
    pin = explicit_role(email)
    if pin:
        return role == pin
    return role == DRIVER and drivers_open()


def _name_from(email):
    """A readable name from an address: rahim.uddin@x -> Rahim Uddin. Replaced by the Google name if it is ever
    shown a better one."""
    local = email.split("@", 1)[0]
    words = [w for w in local.replace(".", " ").replace("_", " ").replace("-", " ").split() if w]
    return " ".join(w.capitalize() for w in words)[:80] or email


def sync_role(store, user, address=""):
    """Correct `user` (a users row) when its address is pinned to another role. Returns the current row."""
    pin = explicit_role(user.get("email"))
    if pin and user["role"] != pin:
        old = user["role"]
        store.update_user(user["id"], role=pin)
        store.drop_sessions_of(user["id"])
        store.audit(None, "user.role.pinned", "user", user["id"], f"{old} -> {pin} (set by the site's access list)",
                    address)
        return store.user(user["id"])
    return user


def ensure_pinned_accounts(store, log=print):
    """At start-up: make sure every listed address has an account with the listed role.

    A missing account is created with no password and no Google identity - the first Google sign-in links it by
    email, exactly as for an account an administrator entered by hand. An account that exists with another role
    is corrected and the change audited. Returns the number of accounts created or corrected."""
    changed = 0
    for role, emails in ((ADMIN, admin_emails()), (CONTROLLER, police_emails()), (DRIVER, driver_emails())):
        for email in sorted(emails):
            if env_role(email) != role:             # on two lists: the stronger one handles it
                continue
            user = store.user_by_email(email)
            if user is None:
                uid = store.add_user(role, _name_from(email), email=email)
                store.audit(None, "user.create", "user", uid, f"{role}, from the site's access list")
                changed += 1
            elif user["role"] != role:
                sync_role(store, user)
                changed += 1
    if changed:
        log(f"access list applied: {changed} account(s) created or corrected")
    return changed
