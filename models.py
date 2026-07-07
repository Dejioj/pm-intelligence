"""
models.py — SQLAlchemy ORM schemas for the PM Intelligence Platform.
Defines Users, Projects, StageTracking logs, Tasks, and ProjectMembers.
"""

from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

# ---------------------------------------------------------------------------
# ROLE CONSTANTS
# ---------------------------------------------------------------------------
ROLE_MANAGER   = "Manager"
ROLE_DEVELOPER = "Developer"  # covers Developer / Client

# ---------------------------------------------------------------------------
# SDLC LABEL MAP  (classifier output index → human-readable string)
# ---------------------------------------------------------------------------
SDLC_LABELS = {
    0: "Waterfall",
    1: "Agile/Scrum",
    2: "V-Model",
    3: "Spiral",
    4: "Incremental",
    5: "RAD Model",
    6: "DevOps Pipeline",
}

# ---------------------------------------------------------------------------
# PHASE CONSTANTS
# ---------------------------------------------------------------------------
PHASES = ["Requirements", "Design", "Development", "Testing", "Deployment"]

# ---------------------------------------------------------------------------
# PHASE OUTCOMES CHECKLIST  (the USP documentation templates)
# ---------------------------------------------------------------------------
PHASE_OUTCOMES = {
    "Requirements": [
        "Business Requirements Document (BRD) signed off",
        "Functional Requirements Specification (FRS) drafted",
        "Use-case diagrams and user stories created",
        "Stakeholder acceptance criteria defined",
        "Risk register v1 initialised",
        "Scope boundary documented and approved",
    ],
    "Design": [
        "System Architecture Document (SAD) approved",
        "Database schema and ERD finalised",
        "UI/UX wireframes and prototypes reviewed",
        "API contracts and interface specifications agreed",
        "Security design and threat model documented",
        "Technical spike results recorded",
    ],
    "Development": [
        "Feature branches merged and code-reviewed",
        "Unit-test suite passing at ≥80 % coverage",
        "CI pipeline green on all environments",
        "Internal API documentation updated",
        "Code quality gate (linting/SAST) passed",
        "Sprint retrospective action items captured",
    ],
    "Testing": [
        "Test plan and test cases executed",
        "Regression suite passed with zero P0 defects",
        "Performance / load test benchmarks met",
        "User Acceptance Testing (UAT) sign-off obtained",
        "Defect log closed or deferred with owner",
        "Test summary report published",
    ],
    "Deployment": [
        "Production deployment runbook executed",
        "Smoke tests passed in production environment",
        "Rollback procedure verified and documented",
        "Monitoring and alerting dashboards live",
        "Go-live communication sent to stakeholders",
        "Post-deployment review scheduled",
    ],
}

# ---------------------------------------------------------------------------
# MODELS
# ---------------------------------------------------------------------------

class User(db.Model):
    __tablename__ = "users"

    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(80),  unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role          = db.Column(db.String(20),  nullable=False, default=ROLE_DEVELOPER)
    created_at    = db.Column(db.DateTime,    default=datetime.utcnow)

    # relationships
    projects_created = db.relationship(
        "Project", back_populates="creator",
        foreign_keys="Project.created_by_id", lazy="dynamic"
    )
    memberships = db.relationship("ProjectMember", back_populates="user", lazy="dynamic")
    tasks       = db.relationship("Task", back_populates="assignee", lazy="dynamic")

    def __repr__(self):
        return f"<User {self.username} [{self.role}]>"


class Project(db.Model):
    __tablename__ = "projects"

    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(120), nullable=False)
    description   = db.Column(db.Text, default="")

    # --- Baseline 6 input features ---
    team_size               = db.Column(db.Float, nullable=False)
    budget_usd              = db.Column(db.Float, nullable=False)
    requirement_flexibility = db.Column(db.Float, nullable=False)   # 1-5
    client_availability     = db.Column(db.Float, nullable=False)   # 1-5
    technical_complexity    = db.Column(db.Float, nullable=False)   # 1-5
    timeline_constraint_weeks = db.Column(db.Float, nullable=False)

    # --- Systemic tracking metrics (updated per phase) ---
    scope_creep_factor  = db.Column(db.Float, default=1.0)
    phase_velocity      = db.Column(db.Float, default=1.0)
    defect_leakage_rate = db.Column(db.Float, default=0.0)

    # --- ML outputs ---
    recommended_sdlc        = db.Column(db.String(40), default="")
    baseline_duration_weeks = db.Column(db.Float, default=0.0)
    projected_duration_weeks = db.Column(db.Float, default=0.0)

    # --- Lifecycle ---
    current_phase = db.Column(db.String(30), default="Requirements")
    status        = db.Column(db.String(20), default="Active")   # Active | Completed | On Hold
    created_at    = db.Column(db.DateTime,   default=datetime.utcnow)
    updated_at    = db.Column(db.DateTime,   default=datetime.utcnow, onupdate=datetime.utcnow)

    # --- Foreign keys ---
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)

    # --- Relationships ---
    creator       = db.relationship("User", back_populates="projects_created",
                                    foreign_keys=[created_by_id])
    members       = db.relationship("ProjectMember", back_populates="project",
                                    cascade="all, delete-orphan")
    stage_logs    = db.relationship("StageTracking", back_populates="project",
                                    cascade="all, delete-orphan", order_by="StageTracking.created_at")
    tasks         = db.relationship("Task", back_populates="project",
                                    cascade="all, delete-orphan")

    def feature_vector(self):
        """Return the 9-element feature array for the neural network."""
        return [
            self.team_size,
            self.budget_usd,
            self.requirement_flexibility,
            self.client_availability,
            self.technical_complexity,
            self.timeline_constraint_weeks,
            self.scope_creep_factor,
            self.phase_velocity,
            self.defect_leakage_rate,
        ]

    def __repr__(self):
        return f"<Project {self.name} [{self.status}]>"


class ProjectMember(db.Model):
    __tablename__ = "project_members"

    id         = db.Column(db.Integer, primary_key=True)
    project_id = db.Column(db.Integer, db.ForeignKey("projects.id"), nullable=False)
    user_id    = db.Column(db.Integer, db.ForeignKey("users.id"),    nullable=False)
    joined_at  = db.Column(db.DateTime, default=datetime.utcnow)

    project = db.relationship("Project", back_populates="members")
    user    = db.relationship("User",    back_populates="memberships")

    __table_args__ = (db.UniqueConstraint("project_id", "user_id", name="uq_member"),)


class StageTracking(db.Model):
    """Immutable log entry written each time a Manager updates the phase metrics."""
    __tablename__ = "stage_tracking"

    id                   = db.Column(db.Integer, primary_key=True)
    project_id           = db.Column(db.Integer, db.ForeignKey("projects.id"), nullable=False)
    phase                = db.Column(db.String(30), nullable=False)
    scope_creep_factor   = db.Column(db.Float, nullable=False)
    phase_velocity       = db.Column(db.Float, nullable=False)
    defect_leakage_rate  = db.Column(db.Float, nullable=False)
    predicted_duration   = db.Column(db.Float, nullable=False)
    notes                = db.Column(db.Text, default="")
    created_at           = db.Column(db.DateTime, default=datetime.utcnow)
    recorded_by_id       = db.Column(db.Integer, db.ForeignKey("users.id"))

    project     = db.relationship("Project", back_populates="stage_logs")
    recorded_by = db.relationship("User")


class Task(db.Model):
    __tablename__ = "tasks"

    STATUS_TODO       = "To Do"
    STATUS_IN_PROGRESS = "In Progress"
    STATUS_DONE       = "Done"
    STATUS_BLOCKED    = "Blocked"

    id          = db.Column(db.Integer, primary_key=True)
    project_id  = db.Column(db.Integer, db.ForeignKey("projects.id"), nullable=False)
    phase       = db.Column(db.String(30), nullable=False)
    title       = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, default="")
    status      = db.Column(db.String(20), default=STATUS_TODO)
    priority    = db.Column(db.String(10), default="Medium")  # Low | Medium | High
    assigned_to_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at  = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    project  = db.relationship("Project",  back_populates="tasks")
    assignee = db.relationship("User",     back_populates="tasks")
