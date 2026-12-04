from datetime import datetime
from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, Float, Text, Enum
from sqlalchemy.orm import relationship
import enum

from ..database.connection import Base


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    HOSPITAL = "hospital"


class TrustStatus(str, enum.Enum):
    TRUSTED = "Trusted"
    SUSPICIOUS = "Suspicious"
    UNTRUSTED = "Untrusted"
    INACTIVE = "Inactive"


class TrainingStatus(str, enum.Enum):
    NOT_STARTED = "Not Started"
    IN_PROGRESS = "In Progress"
    COMPLETED = "Completed"
    FAILED = "Failed"


class AuditEventType(str, enum.Enum):
    LOGIN = "Login"
    LOGOUT = "Logout"
    TRAINING_START = "Training Start"
    TRAINING_COMPLETE = "Training Complete"
    TRAINING_FAILED = "Training Failed"
    MODEL_UPLOAD = "Model Upload"
    MODEL_AGGREGATION = "Model Aggregation"
    WEIGHTS_SENT = "Weights Sent"
    UNLEARNING_REQUEST = "Unlearning Request"
    PRIVACY_CHECK = "Privacy Check"
    TRUST_SCORE_UPDATE = "Trust Score Update"
    ADMIN_ACTION = "Admin Action"
    SYSTEM_EVENT = "System Event"
    DATA_ACTION = "Data Action"
    UPLOAD = "Upload"
    ERROR = "Error"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, index=True, nullable=False)
    email = Column(String(255), unique=True, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=False)
    role = Column(Enum(UserRole), default=UserRole.HOSPITAL, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_login = Column(DateTime)

    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=True)
    hospital = relationship("Hospital", back_populates="users")
    audit_logs = relationship("AuditLog", back_populates="user")


class Hospital(Base):
    __tablename__ = "hospitals"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), unique=True, nullable=False)
    code = Column(String(50), unique=True, nullable=False)
    location = Column(String(255))
    contact_email = Column(String(255))
    contact_phone = Column(String(50))
    trust_score = Column(Float, default=0.85, nullable=False)
    trust_status = Column(Enum(TrustStatus), default=TrustStatus.TRUSTED, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    total_patients = Column(Integer, default=0)
    total_training_samples = Column(Integer, default=0)
    current_accuracy = Column(Float, default=0.0)
    dp_epsilon = Column(Float, default=1.0)
    quantization_enabled = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_seen = Column(DateTime)

    users = relationship("User", back_populates="hospital")
    training_rounds = relationship("TrainingRound", back_populates="hospital")
    model_updates = relationship("ModelUpdate", back_populates="hospital")
    unlearning_requests = relationship("UnlearningRequest", back_populates="hospital")
    local_activities = relationship("AuditLog", back_populates="hospital")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True, nullable=False)
    event_type = Column(Enum(AuditEventType), nullable=False)
    description = Column(Text, nullable=False)
    status = Column(String(50), default="Success")
    ip_address = Column(String(100))
    user_agent = Column(String(500))
    metadata_json = Column(Text)

    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    user = relationship("User", back_populates="audit_logs")

    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=True)
    hospital = relationship("Hospital", back_populates="local_activities")


class GlobalTrainingRound(Base):
    __tablename__ = "global_training_rounds"

    id = Column(Integer, primary_key=True, index=True)
    round_number = Column(Integer, unique=True, nullable=False)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime)
    total_clients = Column(Integer, default=0)
    participating_clients = Column(Integer, default=0)
    global_accuracy = Column(Float)
    global_loss = Column(Float)
    best_accuracy = Column(Float)
    avg_update_size = Column(Float)
    status = Column(Enum(TrainingStatus), default=TrainingStatus.NOT_STARTED, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    client_updates = relationship("ModelUpdate", back_populates="global_round")


class TrainingRound(Base):
    __tablename__ = "training_rounds"

    id = Column(Integer, primary_key=True, index=True)
    round_number = Column(Integer, nullable=False)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime)
    local_epochs = Column(Integer, default=5)
    training_loss = Column(Float)
    training_accuracy = Column(Float)
    validation_loss = Column(Float)
    validation_accuracy = Column(Float)
    num_samples = Column(Integer, default=0)
    status = Column(Enum(TrainingStatus), default=TrainingStatus.NOT_STARTED, nullable=False)
    error_message = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    hospital = relationship("Hospital", back_populates="training_rounds")


class ModelUpdate(Base):
    __tablename__ = "model_updates"

    id = Column(Integer, primary_key=True, index=True)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False)
    global_round_id = Column(Integer, ForeignKey("global_training_rounds.id"), nullable=True)
    round_number = Column(Integer, nullable=False)
    received_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    update_size_bytes = Column(Integer, default=0)
    is_quantized = Column(Boolean, default=False)
    has_dp_noise = Column(Boolean, default=False)
    dp_epsilon_used = Column(Float)
    update_quality_score = Column(Float, default=1.0)
    contribution_weight = Column(Float, default=1.0)
    status = Column(String(50), default="Received")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    hospital = relationship("Hospital", back_populates="model_updates")
    global_round = relationship("GlobalTrainingRound", back_populates="client_updates")


class UnlearningRequest(Base):
    __tablename__ = "unlearning_requests"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String(50), unique=True, nullable=False)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False)
    submitted_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    reason = Column(Text, nullable=False)
    patient_identifiers = Column(Text)
    current_step = Column(Integer, default=1)
    total_steps = Column(Integer, default=5)
    progress_percent = Column(Float, default=0.0)
    status = Column(String(50), default="Pending")
    resolved_at = Column(DateTime)
    resolution_notes = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    hospital = relationship("Hospital", back_populates="unlearning_requests")


class SystemMetrics(Base):
    __tablename__ = "system_metrics"

    id = Column(Integer, primary_key=True, index=True)
    metric_name = Column(String(100), unique=True, nullable=False)
    metric_value = Column(Text)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class ClientAgent(Base):
    __tablename__ = "client_agents"

    id = Column(Integer, primary_key=True, index=True)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False, index=True)
    agent_name = Column(String(100), nullable=False)
    agent_token_hash = Column(String(64), unique=True, nullable=False, index=True)
    tailscale_ip = Column(String(64))
    agent_version = Column(String(50))
    status = Column(String(32), default="offline", nullable=False)  # offline, idle, training, error, revoked
    last_heartbeat = Column(DateTime)
    dataset_version = Column(String(64))
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    revoked_at = Column(DateTime, nullable=True)

    hospital = relationship("Hospital")
    sessions = relationship("AgentSession", back_populates="agent")


class AgentSession(Base):
    __tablename__ = "agent_sessions"

    id = Column(Integer, primary_key=True, index=True)
    agent_id = Column(Integer, ForeignKey("client_agents.id"), nullable=False, index=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    connected_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    disconnected_at = Column(DateTime, nullable=True)
    last_heartbeat = Column(DateTime, default=datetime.utcnow, nullable=False)
    status = Column(String(32), default="active", nullable=False)  # active, disconnected, expired

    agent = relationship("ClientAgent", back_populates="sessions")


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(64), unique=True, nullable=False, index=True)
    experiment_name = Column(String(128))
    training_mode = Column(String(32), default="warm_start", nullable=False)
    status = Column(String(32), default="pending", nullable=False)  # pending, running, completed, failed, interrupted
    config_json = Column(Text)
    num_rounds = Column(Integer, default=10, nullable=False)
    current_round = Column(Integer, default=0, nullable=False)
    best_round = Column(Integer, nullable=True)
    best_val_loss = Column(Float, nullable=True)
    best_val_accuracy = Column(Float, nullable=True)
    approval_status = Column(String(32), default="pending", nullable=False)  # pending, approved, rejected
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class ExperimentParticipant(Base):
    __tablename__ = "experiment_participants"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(64), nullable=False, index=True)
    hospital_code = Column(String(50), nullable=False, index=True)
    joined_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class SystemConfigEntry(Base):
    __tablename__ = "system_config_entries"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String(100), unique=True, nullable=False, index=True)
    value_plain = Column(Text, nullable=True)
    value_encrypted = Column(Text, nullable=True)
    is_secret = Column(Boolean, default=False, nullable=False)
    version = Column(Integer, default=1, nullable=False)
    updated_by = Column(String(100), nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class SystemConfigAudit(Base):
    __tablename__ = "system_config_audits"

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String(100), nullable=False, index=True)
    action = Column(String(32), nullable=False)
    old_value_masked = Column(Text, nullable=True)
    new_value_masked = Column(Text, nullable=True)
    changed_by = Column(String(100), nullable=False)
    changed_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ApprovedModelPackage(Base):
    __tablename__ = "approved_model_packages"

    id = Column(Integer, primary_key=True, index=True)
    model_version = Column(String(64), unique=True, nullable=False, index=True)
    run_id = Column(String(64), nullable=True)
    file_path = Column(Text, nullable=False)
    checksum_sha256 = Column(String(64), nullable=False)
    architecture = Column(String(64), default="ChestCNN", nullable=False)
    input_shape = Column(String(32), default="1x128x128", nullable=False)
    preprocessing_json = Column(Text, nullable=False)
    class_mapping_json = Column(Text, nullable=False)
    approval_status = Column(String(32), default="approved", nullable=False)
    approved_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class HospitalModelSync(Base):
    __tablename__ = "hospital_model_syncs"

    id = Column(Integer, primary_key=True, index=True)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False, index=True)
    model_version = Column(String(64), nullable=False, index=True)
    status = Column(String(32), default="installed", nullable=False)  # installed, failed, pending
    checksum_verified = Column(Boolean, default=False, nullable=False)
    error_message = Column(Text, nullable=True)
    synced_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
