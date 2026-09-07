from typing import TYPE_CHECKING, List, Optional

from frontier.events.base_event import BaseEvent
from frontier.events.batch_stage_end_event import BatchStageEndEvent
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.entities.batch import Batch
    from frontier.entities.batch_stage import BatchStage
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class PrefillLayerEndEvent(BaseEvent):
    """Per-layer completion in the layerwise dense prefill compute chain.

    The chain starts at ``ReplicaStageScheduleEvent`` (layer 0) and advances
    one layer per event. The final event emits ``BatchStageEndEvent`` so the
    existing stage/cluster teardown path stays untouched.

    ``layer_execution_time`` is the single-layer block time in seconds.
    ``residual_execution_time`` is the stage-level remainder (pipeline
    communication, CPU overhead, draft/MTP overshoot) added only at the last
    layer, so the chain total equals the one-shot aggregated prediction.
    """

    def __init__(
        self,
        time: float,
        replica_id: int,
        stage_id: int,
        batch: "Batch",
        dp_id: int,
        layer_id: int,
        num_layers: int,
        layer_execution_time: float,
        cluster_type: ClusterType,
        batch_stage: Optional["BatchStage"] = None,
        is_last_stage: bool = True,
        residual_execution_time: float = 0.0,
    ) -> None:
        super().__init__(time, EventType.PREFILL_LAYER_END)
        self._replica_id = replica_id
        self._stage_id = stage_id
        self._batch = batch
        self._dp_id = dp_id
        self._layer_id = int(layer_id)
        self._num_layers = int(num_layers)
        self._layer_execution_time = float(layer_execution_time)
        self._cluster_type = cluster_type
        self._batch_stage = batch_stage
        self._is_last_stage = bool(is_last_stage)
        self._residual_execution_time = float(residual_execution_time)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        if metrics_store is not None and hasattr(
            metrics_store, "on_prefill_layer_end"
        ):
            metrics_store.on_prefill_layer_end(
                self.time,
                self._replica_id,
                self._stage_id,
                self._batch,
                self._dp_id,
                self._layer_id,
                self._layer_execution_time,
                self._cluster_type,
            )

        if self._layer_id >= self._num_layers - 1:
            # The event time is already the final layer's completion time;
            # only the stage-level residual (PP comm / overhead) is added.
            end_time = self.time + self._residual_execution_time
            if self._batch_stage is None:
                raise ValueError(
                    "PrefillLayerEndEvent requires a BatchStage at the final layer"
                )
            # Layerwise waits (load stalls) extend the wall-clock duration
            # beyond the one-shot prediction; sync the BatchStage payload so
            # on_stage_end/request callbacks see the actual duration.
            scheduled_at = getattr(self._batch_stage, "scheduled_at", None)
            if scheduled_at is not None:
                actual_duration = end_time - scheduled_at
                if actual_duration > 0:
                    self._batch_stage.override_execution_time(actual_duration)
            return [
                BatchStageEndEvent(
                    end_time,
                    self._replica_id,
                    self._stage_id,
                    self._is_last_stage,
                    self._batch,
                    self._batch_stage,
                    self._cluster_type,
                    self._dp_id,
                )
            ]

        next_layer_id = self._layer_id + 1
        replica_scheduler = None
        if scheduler is not None:
            cluster_scheduler = scheduler.get_cluster_scheduler(
                self._cluster_type
            )
            replica_scheduler = cluster_scheduler.get_dp_replica_scheduler(
                self._replica_id, self._dp_id
            )

        if (
            replica_scheduler is not None
            and hasattr(replica_scheduler, "is_layerwise_layer_ready")
            and not replica_scheduler.is_layerwise_layer_ready(
                self._batch, next_layer_id
            )
        ):
            if hasattr(replica_scheduler, "register_layerwise_waiting_batch"):
                replica_scheduler.register_layerwise_waiting_batch(
                    self._batch,
                    layer_id=next_layer_id,
                    stage_id=self._stage_id,
                    num_layers=self._num_layers,
                    layer_execution_time=self._layer_execution_time,
                    residual=self._residual_execution_time,
                    batch_stage=self._batch_stage,
                    is_last_stage=self._is_last_stage,
                    cluster_type=self._cluster_type,
                )
            return []

        # Dense layers are homogeneous: the next layer uses the same block
        # time, optionally scaled by the load/compute interference model.
        next_layer_time = self._layer_execution_time
        if (
            replica_scheduler is not None
            and hasattr(replica_scheduler, "scale_layerwise_compute_time")
        ):
            next_layer_time = replica_scheduler.scale_layerwise_compute_time(
                self._batch, next_layer_time
            )
        layer_start = self.time
        next_load_events = []
        if (
            replica_scheduler is not None
            and hasattr(replica_scheduler, "schedule_layerwise_compute_start")
        ):
            layer_start, next_load_events = (
                replica_scheduler.schedule_layerwise_compute_start(
                    self._batch,
                    layer_id=next_layer_id,
                    start_time=self.time,
                    layer_execution_time=next_layer_time,
                )
            )
        return next_load_events + [
            PrefillLayerEndEvent(
                layer_start + next_layer_time,
                self._replica_id,
                self._stage_id,
                self._batch,
                self._dp_id,
                next_layer_id,
                self._num_layers,
                next_layer_time,
                self._cluster_type,
                self._batch_stage,
                self._is_last_stage,
                self._residual_execution_time,
            )
        ]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "event_type": self.event_type.name,
            "replica_id": self._replica_id,
            "stage_id": self._stage_id,
            "batch_id": self._batch.id,
            "dp_id": self._dp_id,
            "layer_id": self._layer_id,
            "num_layers": self._num_layers,
            "layer_execution_time": self._layer_execution_time,
            "residual_execution_time": self._residual_execution_time,
            "cluster_type": self._cluster_type.name,
            "is_last_stage": self._is_last_stage,
        }
