from dataclasses import dataclass, field

from frontier.config.base_fixed_config import BaseFixedConfig
from frontier.logger import init_logger
from frontier.types import DeviceSKUType

logger = init_logger(__name__)


@dataclass
class BaseDeviceSKUConfig(BaseFixedConfig):
    fp16_tflops: int
    total_memory_gb: int
    # GPU<->host(DRAM) DMA bandwidth (GB/s) for multi-tier KV cache transport
    # (H1.1). Used by the HBM<->DRAM transport segment of store/load.
    # TODO(calibration): defaults below are placeholders pending hardware data;
    # calibrate each SKU before phase 2 transport-latency runs.
    host_link_bandwidth_gbps: float
    # Optional theoretical ceilings.  Frontier's learned execution-time
    # predictor does not consume these fields yet; they are retained as
    # experiment metadata and as inputs to future analytical/roofline models.
    fp4_matmul_tflops: float = 0.0
    fp8_matmul_tflops: float = 0.0
    fp32_matmul_tflops: float = 0.0
    fp16_vector_tflops: float = 0.0
    fp32_vector_tflops: float = 0.0
    hbm_bandwidth_gbps: float = 0.0
    io_lane_rate_gbps: float = 0.0
    io_num_lanes: int = 0


@dataclass
class A40DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 150
    total_memory_gb: int = 45
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.A40


@dataclass
class A100DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 312
    total_memory_gb: int = 80
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.A100

@dataclass
class A800DeviceSKUConfig(BaseDeviceSKUConfig):
    # A800的性能与A100相近，但有一些差异
    fp16_tflops: int = 320  # 可以根据实际情况调整
    total_memory_gb: int = 80
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.A800

@dataclass
class H100DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 1000
    total_memory_gb: int = 80
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.H100


@dataclass
class H800DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 989
    total_memory_gb: int = 80
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.H800


@dataclass
class H200DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 1979
    total_memory_gb: int = 141
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): NVLink host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.H200


@dataclass
class H20DeviceSKUConfig(BaseDeviceSKUConfig):
    # H20 values are grounded in local H20 worker inventory and the bundled
    # MegaScale-Infer hardware table used by this repository's evaluation notes.
    fp16_tflops: int = 148
    total_memory_gb: int = 96
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.H20


@dataclass
class RtxPro6000DeviceSKUConfig(BaseDeviceSKUConfig):
    # NVIDIA RTX PRO 6000 Blackwell Server Edition: 96 GB GDDR7 and
    # 1 PFLOP FP16/BF16 Tensor Core throughput per NVIDIA's official specs.
    fp16_tflops: int = 1000
    total_memory_gb: int = 96
    host_link_bandwidth_gbps: float = 0.0  # TODO(calibration): PCIe host-link bw

    @staticmethod
    def get_type():
        return DeviceSKUType.RTX_PRO_6000


@dataclass
class Theoretical288GDeviceSKUConfig(BaseDeviceSKUConfig):
    """User-supplied theoretical accelerator for SSD/KV-cache experiments.

    The name deliberately avoids claiming equivalence to a commercial GPU.
    Values are peak specifications, not measured sustained performance.
    """

    fp16_tflops: int = 945
    total_memory_gb: int = 288
    # Provisional four-lane path: 4 * 112 Gbit/s / 8 = 56 GB/s.
    # The full device owns 60 lanes (840 GB/s aggregate serialization ceiling),
    # but those lanes are shared by full-mesh, switch and storage paths.
    host_link_bandwidth_gbps: float = 56.0
    fp4_matmul_tflops: float = 3780.0
    fp8_matmul_tflops: float = 1890.0
    fp32_matmul_tflops: float = 59.0
    fp16_vector_tflops: float = 59.0
    fp32_vector_tflops: float = 29.5
    hbm_bandwidth_gbps: float = 8000.0
    io_lane_rate_gbps: float = 112.0
    io_num_lanes: int = 60

    @staticmethod
    def get_type():
        return DeviceSKUType.THEORETICAL_288G
