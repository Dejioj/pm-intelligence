"""
app.py — PM Intelligence Platform
Flask server: authentication, database queries, ML prediction routing, and AJAX endpoints.

Drop this file alongside sdlc_nn_model.pkl, scheduling_nn_model.pkl, and scaler.pkl,
then run:  python app.py
"""

import os
import pickle
import logging
import numpy as np
from functools import wraps
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, abort
)
from werkzeug.security import generate_password_hash, check_password_hash
from models import (
    db, User, Project, ProjectMember, StageTracking, Task,
    SDLC_LABELS, PHASES, PHASE_OUTCOMES,
    ROLE_MANAGER, ROLE_DEVELOPER,
)

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("pm_app")

# ---------------------------------------------------------------------------
# APP FACTORY
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-in-prod-2024")

app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + os.path.join(BASE_DIR, "pm_intelligence.db")
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

# ---------------------------------------------------------------------------
# LOAD ML ASSETS AT STARTUP
# ---------------------------------------------------------------------------
def _load_pkl(filename: str):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        log.error("Model file not found: %s", path)
        return None
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    log.info("Loaded %s  (%s)", filename, type(obj).__name__)
    return obj


SDLC_MODEL      = _load_pkl("sdlc_nn_model.pkl")       # MLPClassifier
SCHEDULE_MODEL  = _load_pkl("scheduling_nn_model.pkl")  # MLPRegressor
SCALER          = _load_pkl("scaler.pkl")

MODELS_READY = all(m is not None for m in (SDLC_MODEL, SCHEDULE_MODEL, SCALER))
if not MODELS_READY:
    log.warning(
        "One or more ML assets failed to load — prediction endpoints will "
        "return placeholder values."
    )

# ---------------------------------------------------------------------------
# ML PREDICTION HELPERS
# ---------------------------------------------------------------------------

def run_prediction(features: list) -> dict:
    """
    Run the 9-feature array through the scaler and both neural networks.

    Returns:
        {
          "sdlc_index":       int,
          "sdlc_label":       str,
          "duration_weeks":   float,
        }
    """
    default = {"sdlc_index": 1, "sdlc_label": "Agile/Scrum", "duration_weeks": 12.0}

    if not MODELS_READY:
        log.warning("Models not ready — returning defaults.")
        return default

    try:
        arr   = np.array(features, dtype=float).reshape(1, -1)
        scaled = SCALER.transform(arr)

        sdlc_idx      = int(SDLC_MODEL.predict(scaled)[0])
        duration_raw  = float(SCHEDULE_MODEL.predict(scaled)[0])

        # Guard against nonsensical outputs
        sdlc_idx     = max(0, min(sdlc_idx, len(SDLC_LABELS) - 1))
        duration_raw = max(1.0, round(duration_raw, 1))

        return {
            "sdlc_index":     sdlc_idx,
            "sdlc_label":     SDLC_LABELS.get(sdlc_idx, "Agile/Scrum"),
            "duration_weeks": duration_raw,
        }
    except Exception as exc:
        log.exception("Prediction error: %s", exc)
        return default

# ---------------------------------------------------------------------------
# AUTH DECORATORS
# ---------------------------------------------------------------------------

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def manager_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        if session.get("user_role") != ROLE_MANAGER:
            abort(403)
        return f(*args, **kwargs)
    return decorated


def get_current_user() -> User | None:
    uid = session.get("user_id")
    return db.session.get(User, uid) if uid else None

# ---------------------------------------------------------------------------
# CONTEXT PROCESSOR
# ---------------------------------------------------------------------------

@app.context_processor
def inject_globals():
    return {
        "current_user":       get_current_user(),
        "PHASES":              PHASES,
        "ROLE_MANAGER":        ROLE_MANAGER,
        "now":                 datetime.utcnow(),
        # All Developer-role users, available to any template that needs them
        # (e.g. project_detail's "Add Team Member" panel)
        "context_developers":  User.query.filter_by(role=ROLE_DEVELOPER).all(),
    }

# ---------------------------------------------------------------------------
# AUTH ROUTES
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            session.clear()
            session["user_id"]   = user.id
            session["user_role"] = user.role
            session["username"]  = user.username
            flash(f"Welcome back, {user.username}!", "success")
            return redirect(url_for("dashboard"))
        flash("Incorrect username or password.", "error")

    return render_template("login.html", page="login")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")
        role     = request.form.get("role", ROLE_DEVELOPER)

        if role not in (ROLE_MANAGER, ROLE_DEVELOPER):
            role = ROLE_DEVELOPER

        # Validation
        errors = []
        if not username or len(username) < 3:
            errors.append("Username must be at least 3 characters.")
        if not email or "@" not in email:
            errors.append("A valid email address is required.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm:
            errors.append("Passwords do not match.")
        if User.query.filter_by(username=username).first():
            errors.append("Username already taken.")
        if User.query.filter_by(email=email).first():
            errors.append("Email already registered.")

        if errors:
            for e in errors:
                flash(e, "error")
            return render_template(
                "login.html", page="register",
                form_data={"username": username, "email": email, "role": role}
            )

        new_user = User(
            username      = username,
            email         = email,
            password_hash = generate_password_hash(password),
            role          = role,
        )
        db.session.add(new_user)
        db.session.commit()
        flash("Account created — you can now log in.", "success")
        return redirect(url_for("login"))

    return render_template("login.html", page="register")


@app.route("/logout")
@login_required
def logout():
    session.clear()
    flash("You've been signed out.", "info")
    return redirect(url_for("login"))

# ---------------------------------------------------------------------------
# DASHBOARD — Manager view
# ---------------------------------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():
    user = get_current_user()

    if user.role == ROLE_MANAGER:
        projects = (
            Project.query
            .filter_by(created_by_id=user.id)
            .order_by(Project.created_at.desc())
            .all()
        )
        # global metrics
        total_projects    = len(projects)
        active_projects   = sum(1 for p in projects if p.status == "Active")
        completed_projects = sum(1 for p in projects if p.status == "Completed")
        avg_duration       = (
            round(sum(p.projected_duration_weeks for p in projects) / total_projects, 1)
            if total_projects else 0
        )
        developers = User.query.filter_by(role=ROLE_DEVELOPER).all()
    else:
        # Developer / Client: see projects they're members of
        memberships = ProjectMember.query.filter_by(user_id=user.id).all()
        project_ids = [m.project_id for m in memberships]
        projects = (
            Project.query.filter(Project.id.in_(project_ids))
            .order_by(Project.created_at.desc())
            .all()
        ) if project_ids else []
        total_projects = active_projects = completed_projects = avg_duration = 0
        developers = []

    return render_template(
        "dashboard.html",
        projects          = projects,
        total_projects    = total_projects,
        active_projects   = active_projects,
        completed_projects = completed_projects,
        avg_duration       = avg_duration,
        developers         = developers,
        sdlc_labels        = list(SDLC_LABELS.values()),
    )

# ---------------------------------------------------------------------------
# CREATE PROJECT (Manager only)
# ---------------------------------------------------------------------------

@app.route("/project/new", methods=["POST"])
@manager_required
def create_project():
    user = get_current_user()

    try:
        name         = request.form.get("name", "Untitled Project").strip()
        description  = request.form.get("description", "").strip()
        team_size    = float(request.form.get("team_size", 5))
        budget_usd   = float(request.form.get("budget_usd", 50000))
        req_flex     = float(request.form.get("requirement_flexibility", 3))
        client_avail = float(request.form.get("client_availability", 3))
        tech_complex = float(request.form.get("technical_complexity", 3))
        timeline_wks = float(request.form.get("timeline_constraint_weeks", 12))

        # Clamp range values
        req_flex     = max(1.0, min(req_flex,     5.0))
        client_avail = max(1.0, min(client_avail, 5.0))
        tech_complex = max(1.0, min(tech_complex, 5.0))

    except (TypeError, ValueError) as exc:
        flash(f"Invalid input: {exc}", "error")
        return redirect(url_for("dashboard"))

    # Build initial feature vector with tracking defaults
    features = [
        team_size, budget_usd, req_flex, client_avail,
        tech_complex, timeline_wks,
        1.0,  # scope_creep_factor default
        1.0,  # phase_velocity default
        0.0,  # defect_leakage_rate default
    ]
    result = run_prediction(features)

    project = Project(
        name                    = name,
        description             = description,
        team_size               = team_size,
        budget_usd              = budget_usd,
        requirement_flexibility = req_flex,
        client_availability     = client_avail,
        technical_complexity    = tech_complex,
        timeline_constraint_weeks = timeline_wks,
        scope_creep_factor      = 1.0,
        phase_velocity          = 1.0,
        defect_leakage_rate     = 0.0,
        recommended_sdlc        = result["sdlc_label"],
        baseline_duration_weeks = result["duration_weeks"],
        projected_duration_weeks = result["duration_weeks"],
        current_phase           = "Requirements",
        status                  = "Active",
        created_by_id           = user.id,
    )
    db.session.add(project)
    db.session.flush()  # get project.id before commit

    # Seed default tasks for each phase
    _seed_default_tasks(project)

    # Initial stage log
    log_entry = StageTracking(
        project_id          = project.id,
        phase               = "Requirements",
        scope_creep_factor  = 1.0,
        phase_velocity      = 1.0,
        defect_leakage_rate = 0.0,
        predicted_duration  = result["duration_weeks"],
        notes               = "Initial baseline prediction.",
        recorded_by_id      = user.id,
    )
    db.session.add(log_entry)
    db.session.commit()

    flash(f'Project "{name}" created. ML recommends {result["sdlc_label"]}.', "success")
    return redirect(url_for("project_detail", project_id=project.id))


def _seed_default_tasks(project: Project):
    """Create a handful of starter tasks for each SDLC phase."""
    default_tasks = {
        "Requirements": [
            "Conduct stakeholder discovery interviews",
            "Draft Functional Requirements Specification",
            "Define acceptance criteria and DoD",
        ],
        "Design": [
            "Produce system architecture diagram",
            "Design database schema and ERD",
            "Create UI/UX wireframes",
        ],
        "Development": [
            "Set up CI/CD pipeline and repository",
            "Implement core feature modules",
            "Conduct peer code reviews",
        ],
        "Testing": [
            "Write and execute unit test suite",
            "Perform integration and regression testing",
            "Conduct User Acceptance Testing (UAT)",
        ],
        "Deployment": [
            "Execute production deployment runbook",
            "Verify monitoring and alerting dashboards",
            "Deliver post-deployment handover report",
        ],
    }
    for phase, titles in default_tasks.items():
        for title in titles:
            db.session.add(Task(
                project_id = project.id,
                phase      = phase,
                title      = title,
                status     = Task.STATUS_TODO,
                priority   = "Medium",
            ))

# ---------------------------------------------------------------------------
# PROJECT DETAIL — Tracking Terminal
# ---------------------------------------------------------------------------

@app.route("/project/<int:project_id>")
@login_required
def project_detail(project_id: int):
    project = db.session.get(Project, project_id)
    if not project:
        abort(404)

    user = get_current_user()
    # Access check: manager who owns it, or a member
    is_owner  = (user.role == ROLE_MANAGER and project.created_by_id == user.id)
    is_member = ProjectMember.query.filter_by(
        project_id=project_id, user_id=user.id
    ).first() is not None

    if not (is_owner or is_member):
        abort(403)

    tasks_by_phase = {}
    for phase in PHASES:
        tasks_by_phase[phase] = (
            Task.query.filter_by(project_id=project_id, phase=phase)
            .order_by(Task.priority.desc(), Task.created_at)
            .all()
        )

    stage_logs = (
        StageTracking.query
        .filter_by(project_id=project_id)
        .order_by(StageTracking.created_at.desc())
        .limit(20)
        .all()
    )

    # Members for assignment dropdown
    members = [pm.user for pm in project.members]

    return render_template(
        "project_detail.html",
        project         = project,
        tasks_by_phase  = tasks_by_phase,
        stage_logs      = stage_logs,
        phase_outcomes  = PHASE_OUTCOMES,
        members         = members,
        is_owner        = is_owner,
        task_statuses   = [Task.STATUS_TODO, Task.STATUS_IN_PROGRESS,
                           Task.STATUS_DONE, Task.STATUS_BLOCKED],
        priorities      = ["Low", "Medium", "High"],
    )

# ---------------------------------------------------------------------------
# AJAX — Live Prediction Update
# ---------------------------------------------------------------------------

@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    """
    Accepts JSON: { project_id, scope_creep_factor, phase_velocity,
                    defect_leakage_rate, current_phase }
    Returns JSON: { sdlc_label, duration_weeks, delta_weeks }
    Persists the updated metrics and logs a StageTracking entry.
    """
    data = request.get_json(force=True, silent=True) or {}
    user = get_current_user()

    project_id = data.get("project_id")
    project    = db.session.get(Project, project_id) if project_id else None
    if not project:
        return jsonify({"error": "Project not found"}), 404

    # Permission: manager owner only
    if user.role != ROLE_MANAGER or project.created_by_id != user.id:
        return jsonify({"error": "Forbidden"}), 403

    try:
        scf  = float(data.get("scope_creep_factor",  project.scope_creep_factor))
        pv   = float(data.get("phase_velocity",       project.phase_velocity))
        dlr  = float(data.get("defect_leakage_rate",  project.defect_leakage_rate))
        phase = str(data.get("current_phase", project.current_phase))

        # Clamp to sensible bounds
        scf = max(1.0, min(scf,  2.0))
        pv  = max(0.3, min(pv,   1.5))
        dlr = max(0.0, min(dlr,  0.4))

    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid parameters: {exc}"}), 400

    features = [
        project.team_size,
        project.budget_usd,
        project.requirement_flexibility,
        project.client_availability,
        project.technical_complexity,
        project.timeline_constraint_weeks,
        scf, pv, dlr,
    ]
    result = run_prediction(features)
    delta  = round(result["duration_weeks"] - project.baseline_duration_weeks, 1)

    # Persist
    project.scope_creep_factor   = scf
    project.phase_velocity       = pv
    project.defect_leakage_rate  = dlr
    project.current_phase        = phase
    project.projected_duration_weeks = result["duration_weeks"]

    log_entry = StageTracking(
        project_id          = project.id,
        phase               = phase,
        scope_creep_factor  = scf,
        phase_velocity      = pv,
        defect_leakage_rate = dlr,
        predicted_duration  = result["duration_weeks"],
        notes               = data.get("notes", ""),
        recorded_by_id      = user.id,
    )
    db.session.add(log_entry)
    db.session.commit()

    return jsonify({
        "sdlc_label":    result["sdlc_label"],
        "duration_weeks": result["duration_weeks"],
        "delta_weeks":   delta,
    })

# ---------------------------------------------------------------------------
# TASK ROUTES
# ---------------------------------------------------------------------------

@app.route("/task/update", methods=["POST"])
@login_required
def update_task():
    """Update task status (Developer or Manager)."""
    data      = request.get_json(force=True, silent=True) or {}
    task_id   = data.get("task_id")
    new_status = data.get("status")
    user      = get_current_user()

    task = db.session.get(Task, task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404

    project = db.session.get(Project, task.project_id)
    is_owner  = (user.role == ROLE_MANAGER and project.created_by_id == user.id)
    is_member = ProjectMember.query.filter_by(
        project_id=project.id, user_id=user.id
    ).first() is not None

    if not (is_owner or is_member):
        return jsonify({"error": "Forbidden"}), 403

    valid_statuses = [Task.STATUS_TODO, Task.STATUS_IN_PROGRESS,
                      Task.STATUS_DONE, Task.STATUS_BLOCKED]
    if new_status not in valid_statuses:
        return jsonify({"error": "Invalid status"}), 400

    task.status     = new_status
    task.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify({"ok": True, "status": task.status})


@app.route("/task/add", methods=["POST"])
@manager_required
def add_task():
    """Manager adds a new task to a project phase."""
    data       = request.get_json(force=True, silent=True) or {}
    project_id = data.get("project_id")
    phase      = data.get("phase")
    title      = data.get("title", "").strip()
    priority   = data.get("priority", "Medium")
    user       = get_current_user()

    project = db.session.get(Project, project_id)
    if not project or project.created_by_id != user.id:
        return jsonify({"error": "Forbidden"}), 403
    if phase not in PHASES:
        return jsonify({"error": "Invalid phase"}), 400
    if not title:
        return jsonify({"error": "Task title required"}), 400

    task = Task(
        project_id = project_id,
        phase      = phase,
        title      = title,
        priority   = priority,
        status     = Task.STATUS_TODO,
    )
    db.session.add(task)
    db.session.commit()
    return jsonify({"ok": True, "task_id": task.id, "title": task.title,
                    "status": task.status, "priority": task.priority})


@app.route("/task/assign", methods=["POST"])
@manager_required
def assign_task():
    data       = request.get_json(force=True, silent=True) or {}
    task_id    = data.get("task_id")
    user_id    = data.get("user_id")
    user       = get_current_user()

    task    = db.session.get(Task, task_id)
    project = db.session.get(Project, task.project_id) if task else None
    if not task or not project or project.created_by_id != user.id:
        return jsonify({"error": "Forbidden"}), 403

    task.assigned_to_id = user_id or None
    db.session.commit()
    assignee = db.session.get(User, user_id) if user_id else None
    return jsonify({"ok": True, "assigned_to": assignee.username if assignee else None})

# ---------------------------------------------------------------------------
# MEMBER MANAGEMENT
# ---------------------------------------------------------------------------

@app.route("/project/<int:project_id>/add_member", methods=["POST"])
@manager_required
def add_member(project_id: int):
    user    = get_current_user()
    project = db.session.get(Project, project_id)
    if not project or project.created_by_id != user.id:
        abort(403)

    member_id = request.form.get("member_id")
    if member_id:
        existing = ProjectMember.query.filter_by(
            project_id=project_id, user_id=int(member_id)
        ).first()
        if not existing:
            db.session.add(ProjectMember(
                project_id=project_id, user_id=int(member_id)
            ))
            db.session.commit()
            flash("Team member added.", "success")
        else:
            flash("That user is already on the project.", "info")

    return redirect(url_for("project_detail", project_id=project_id))

# ---------------------------------------------------------------------------
# PROJECT STATUS
# ---------------------------------------------------------------------------

@app.route("/project/<int:project_id>/advance_phase", methods=["POST"])
@manager_required
def advance_phase(project_id: int):
    user    = get_current_user()
    project = db.session.get(Project, project_id)
    if not project or project.created_by_id != user.id:
        abort(403)

    idx = PHASES.index(project.current_phase) if project.current_phase in PHASES else 0
    if idx < len(PHASES) - 1:
        project.current_phase = PHASES[idx + 1]
        db.session.commit()
        flash(f"Project advanced to {project.current_phase}.", "success")
    else:
        project.status = "Completed"
        db.session.commit()
        flash("All phases complete — project marked as Completed.", "success")

    return redirect(url_for("project_detail", project_id=project_id))


@app.route("/project/<int:project_id>/set_status", methods=["POST"])
@manager_required
def set_project_status(project_id: int):
    user    = get_current_user()
    project = db.session.get(Project, project_id)
    if not project or project.created_by_id != user.id:
        abort(403)

    new_status = request.form.get("status", "Active")
    if new_status in ("Active", "Completed", "On Hold"):
        project.status = new_status
        db.session.commit()
        flash(f"Project status set to {new_status}.", "success")

    return redirect(url_for("project_detail", project_id=project_id))

# ---------------------------------------------------------------------------
# ERROR HANDLERS
# ---------------------------------------------------------------------------

@app.errorhandler(403)
def forbidden(_):
    return render_template("login.html", error_code=403,
                           error_msg="You don't have permission to access this page."), 403


@app.errorhandler(404)
def not_found(_):
    return render_template("login.html", error_code=404,
                           error_msg="The page you're looking for doesn't exist."), 404

# ---------------------------------------------------------------------------
# DB INIT + DEMO SEED
# ---------------------------------------------------------------------------

def _seed_demo_data():
    """Create demo Manager and Developer accounts if the DB is empty."""
    if User.query.count() > 0:
        return

    mgr = User(
        username      = "admin",
        email         = "admin@pmplatform.dev",
        password_hash = generate_password_hash("admin123"),
        role          = ROLE_MANAGER,
    )
    dev = User(
        username      = "developer1",
        email         = "dev1@pmplatform.dev",
        password_hash = generate_password_hash("dev123"),
        role          = ROLE_DEVELOPER,
    )
    db.session.add_all([mgr, dev])
    db.session.commit()
    log.info("Demo accounts seeded — admin/admin123 | developer1/dev123")


with app.app_context():
    db.create_all()
    _seed_demo_data()

# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
