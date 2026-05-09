#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# Todo: Once https://github.com/vllm-project/vllm/issues/22246 is merged in vllm. Remove this updator.
import numpy
import torch
import torch.distributed as dist
import vllm.envs as envs
from vllm.logger import logger

from vllm_ascend.distributed.parallel_state import get_dynamic_eplb_group
from vllm_ascend.eplb.adaptor.vllm_adaptor import VllmEplbAdaptor
from vllm_ascend.eplb.core.eplb_device_transfer_loader import D2DExpertWeightLoader
from vllm_ascend.eplb.core.eplb_worker import EplbProcess

DEBUG_LOGGER = False
METRICS_CALCULATION_HEAT_COLLECTION_INTERVAL = True
METRICS_CALCULATION_FORWARD_END = True
MARKER = "LOFOTEN"
import time

from datetime import datetime
def generate_timestamp():
    dt = datetime.now()
    return dt.strftime('%Y-%m-%d %H:%M:%S') + f'.{dt.microsecond // 1000:03d}'

class EplbUpdator:
    def __init__(self, eplb_config, loader: D2DExpertWeightLoader, eplb_process: EplbProcess, process):
        self.eplb_config = eplb_config
        self.multi_stage = eplb_config.eplb_policy_type == 3
        self.init_eplb(self.eplb_config.expert_map_path, process)
        self.eplb_loader = loader
        self.eplb_process = eplb_process
        self.shared_dict = self.eplb_process.shared_dict
        self.comm_group = get_dynamic_eplb_group()

    def set_adaptor(self, adaptor: VllmEplbAdaptor):
        self.adaptor = adaptor
        self.num_moe_layers = self.adaptor.num_moe_layers
        local_load = self.adaptor.get_rank_expert_workload()
        self.world_size = dist.get_world_size()
        self.device = local_load.device
        self.eplb_loader.num_layers = self.adaptor.num_dense_layers + self.adaptor.num_moe_layers

    def init_eplb(self, expert_map_path, process):
        self.rank_id = dist.get_rank()
        self.num_expert_load_gather = 10
        self.periodic_load_gather = True
        self.expert_heat_collection_interval: torch.int64 = self.eplb_config.expert_heat_collection_interval
        self.expert_map_path = expert_map_path
        self.expert_map_record_path = self.eplb_config.expert_map_record_path

        if True: logger.info("{} [eplb_updator.py - init_eplb()] Current timestamp: {}".format(MARKER, generate_timestamp()))
        if DEBUG_LOGGER: logger.info("{} [eplb_updator.py - init_eplb()] self.eplb_config: {}".format(MARKER, self.eplb_config))

        try:
            if not envs.VLLM_ALLOW_EXPERT_LOAD_COLLECTING:
                self.num_expert_load_gather = self.expert_heat_collection_interval
                self.periodic_load_gather = False
        except Exception:
            self.num_expert_load_gather = self.expert_heat_collection_interval
            self.periodic_load_gather = False

        self.reqs = []
        self.update_info_all = []

        self.cur_iterations: torch.int64 = 0
        self.overall_iterations: torch.int64 = 0

        self.overall_max_load_among_expert_instances = []
        self.overall_min_load_among_expert_instances = []
        self.overall_mean_load_among_expert_instances = []
        self.overall_expert_balancedness = []
        self.overall_max_load_among_accelerators = []
        self.overall_min_load_among_accelerators = []
        self.overall_mean_load_among_accelerators = []
        self.overall_accelerator_balancedness = []
        self.overall_max_load_among_devices = []
        self.overall_min_load_among_devices = []
        self.overall_mean_load_among_devices = []
        self.overall_device_balancedness = []
        self.overall_expert_max_min_ratio = []
        self.overall_accelerator_max_min_ratio = []
        self.overall_device_max_min_ratio = []
        self.overall_expert_gini_index = []
        self.overall_accelerator_gini_index = []
        self.overall_device_gini_index = []

        self.overall_max_load_among_expert_instances_nparray = None
        self.overall_min_load_among_expert_instances_nparray = None
        self.overall_mean_load_among_expert_instances_nparray = None
        self.overall_expert_balancedness_nparray = None
        self.overall_max_load_among_accelerators_nparray = None
        self.overall_min_load_among_accelerators_nparray = None
        self.overall_mean_load_among_accelerators_nparray = None
        self.overall_accelerator_balancedness_nparray = None
        self.overall_max_load_among_devices_nparray = None
        self.overall_min_load_among_devices_nparray = None
        self.overall_mean_load_among_devices_nparray = None
        self.overall_device_balancedness_nparray = None
        self.overall_expert_max_min_ratio_nparray = None
        self.overall_accelerator_max_min_ratio_nparray = None
        self.overall_device_max_min_ratio_nparray = None
        self.overall_expert_gini_index_nparray = None
        self.overall_accelerator_gini_index_nparray = None
        self.overall_device_gini_index_nparray = None

        self.overall_max_load_among_expert_instances_mean = 0
        self.overall_min_load_among_expert_instances_mean = 0
        self.overall_mean_load_among_expert_instances_mean = 0
        self.overall_expert_balancedness_mean = 0
        self.overall_max_load_among_accelerators_mean = 0
        self.overall_min_load_among_accelerators_mean = 0
        self.overall_mean_load_among_accelerators_mean = 0
        self.overall_accelerator_balancedness_mean = 0
        self.overall_max_load_among_devices_mean = 0
        self.overall_min_load_among_devices_mean = 0
        self.overall_mean_load_among_devices_mean = 0
        self.overall_device_balancedness_mean = 0
        self.overall_expert_max_min_ratio_mean = 0
        self.overall_accelerator_max_min_ratio_mean = 0
        self.overall_device_max_min_ratio_mean = 0
        self.overall_expert_gini_index_mean = 0
        self.overall_accelerator_gini_index_mean = 0
        self.overall_device_gini_index_mean = 0

        self.overall_max_load_among_expert_instances_max = 0
        self.overall_min_load_among_expert_instances_max = 0
        self.overall_mean_load_among_expert_instances_max = 0
        self.overall_expert_balancedness_max = 0
        self.overall_max_load_among_accelerators_max = 0
        self.overall_min_load_among_accelerators_max = 0
        self.overall_mean_load_among_accelerators_max = 0
        self.overall_accelerator_balancedness_max = 0
        self.overall_max_load_among_devices_max = 0
        self.overall_min_load_among_devices_max = 0
        self.overall_mean_load_among_devices_max = 0
        self.overall_device_balancedness_max = 0
        self.overall_expert_max_min_ratio_max = 0
        self.overall_accelerator_max_min_ratio_max = 0
        self.overall_device_max_min_ratio_max = 0
        self.overall_expert_gini_index_max = 0
        self.overall_accelerator_gini_index_max = 0
        self.overall_device_gini_index_max = 0

        self.overall_max_load_among_expert_instances_min = 0
        self.overall_min_load_among_expert_instances_min = 0
        self.overall_mean_load_among_expert_instances_min = 0
        self.overall_expert_balancedness_min = 0
        self.overall_max_load_among_accelerators_min = 0
        self.overall_min_load_among_accelerators_min = 0
        self.overall_mean_load_among_accelerators_min = 0
        self.overall_accelerator_balancedness_min = 0
        self.overall_max_load_among_devices_min = 0
        self.overall_min_load_among_devices_min = 0
        self.overall_mean_load_among_devices_min = 0
        self.overall_device_balancedness_min = 0
        self.overall_expert_max_min_ratio_min = 0
        self.overall_accelerator_max_min_ratio_min = 0
        self.overall_device_max_min_ratio_min = 0
        self.overall_expert_gini_index_min = 0
        self.overall_accelerator_gini_index_min = 0
        self.overall_device_gini_index_min = 0

        self.algorithm_execution_interval: torch.int64 = self.eplb_config.algorithm_execution_interval

        self.process = process

        logger.info(f"[ModelRunner] Launched EPLB process (pid={self.process.pid})")

    # Self-defined iteration printer
    def overall_iteration_printer(self, caller_function_name):
        if True and self.rank_id == 0: logger.info("{} [eplb_updator.py - {}()] Overall Iteration Number: {}, Cur Iteration Number: {}".format(MARKER, caller_function_name, self.overall_iterations, self.cur_iterations))

    def update_iteration(self):
        self.cur_iterations += 1
        self.overall_iterations += 1
        if self.cur_iterations == (
            self.expert_heat_collection_interval + self.algorithm_execution_interval + self.num_moe_layers
        ):
            if self.expert_map_record_path is not None:
                self.adaptor._export_tensor_to_file(self.shared_dict["expert_maps"], self.expert_map_record_path)

            self.adaptor.model.clear_all_moe_loads()
            self.cur_iterations = 0

    def get_update_info_flag(self):
        return self.cur_iterations == (self.expert_heat_collection_interval + self.algorithm_execution_interval - 1)

    def wakeup_eplb_worker_flag(self):
        return self.cur_iterations == (self.expert_heat_collection_interval - 1)

    def update_expert_weight_flag(self):
        weight_update_counter = self.cur_iterations - (
            self.expert_heat_collection_interval + self.algorithm_execution_interval
        )
        return weight_update_counter >= 0 and weight_update_counter < self.num_moe_layers

    def wakeup_eplb_worker(self):
        self.eplb_process.planner_q.put(1)

    def forward_before(self):
        # Batch after eplb process being triggered, get update info provided by eplb process
        self.overall_iteration_printer("forward_before")
        if self.get_update_info_flag():
            self.update_info_all = self.eplb_process.block_update_q.get()
        if self.update_expert_weight_flag():
            (expert_send_info, expert_recv_info, updated_expert_map, log2phy_map, layer_id) = self.update_info_all.pop(
                0
            )
            log2phy_map_this_rank = torch.from_numpy(numpy.array(log2phy_map))
            self.eplb_loader.set_log2phy_map(log2phy_map_this_rank)
            updated_expert_map_this_rank = torch.from_numpy(numpy.array(updated_expert_map))
            self.eplb_loader.generate_expert_d2d_transfer_task(
                expert_send_info,
                expert_recv_info,
                updated_expert_map_this_rank,
                layer_id + self.adaptor.num_dense_layers,
            )

            # set asynchronous stream for d2d expert weight update
            self.reqs = []
            self.eplb_loader.asyn_expert_weight_transfer(self.reqs)

    def forward_end(self):
        if self.wakeup_eplb_worker_flag():
            self.compute_and_set_moe_load()
            self.wakeup_eplb_worker()

        if self.update_expert_weight_flag() and self.expert_map_record_path is None:
            self.eplb_loader.update_expert_map_and_weight(self.reqs)

        self.update_iteration()
        self.overall_iteration_printer("forward_end")
        if METRICS_CALCULATION_FORWARD_END: eplb_metrics_dict = self.eplb_metrics_calculator(
            self.shared_dict["moe_load"], "heat_collection_interval", self.overall_iterations)

    def compute_and_set_moe_load(self):
        local_load = self.adaptor.get_rank_expert_workload().unsqueeze(1)
        moe_load = self.comm_group.all_gather(local_load, dim=1).cpu()

        if self.multi_stage:
            moe_load = moe_load.permute(2, 0, 1, 3)

        self.shared_dict["moe_load"] = moe_load
        logger.debug(f"[ModelRunner] Updated shared_dict['moe_load'] shape={moe_load.shape}")
        if True: logger.info("{} [eplb_updator.py - compute_and_set_moe_load()] Current timestamp: {}".format(MARKER, generate_timestamp()))
        if True: logger.info("{} [eplb_updator.py - compute_and_set_moe_load()] self.shared_dict[moe_load] shape: {}, current timestamp: {}".format(MARKER, numpy.array(self.shared_dict["moe_load"]).shape, generate_timestamp()))
        if DEBUG_LOGGER: logger.info("{} [eplb_updator.py - compute_and_set_moe_load()] self.shared_dict[moe_load]: {}".format(MARKER, self.shared_dict["moe_load"]))
        if True: logger.info("{} [eplb_updator.py - compute_and_set_moe_load()] self.shared_dict[expert_maps] shape: {}, current timestamp: {}".format(MARKER, numpy.array(self.shared_dict["expert_maps"]).shape, generate_timestamp()))
        if DEBUG_LOGGER: logger.info("{} [eplb_updator.py - compute_and_set_moe_load()] self.shared_dict[expert_maps]: {}".format(MARKER, self.shared_dict["expert_maps"]))
        if DEBUG_LOGGER: count = sum(1 for mat in self.shared_dict["expert_maps"] for row in mat for val in row if val != -1)
        if DEBUG_LOGGER: logger.info("{} [eplb_updator.py - compute_and_set_moe_load()] self.shared_dict[expert_maps] non -1 count: {}".format(MARKER, count))

        if METRICS_CALCULATION_HEAT_COLLECTION_INTERVAL: eplb_metrics_dict = self.eplb_metrics_calculator(self.shared_dict["moe_load"], "heat_collection_interval")

        return moe_load

    # Self-defined eplb metrics calculator
    def eplb_metrics_calculator(self, moe_load, trigger_note, iteration = None):
        start_time = time.perf_counter()
        assert trigger_note in ["forward_end", "heat_collection_interval"]
        current_timestamp = generate_timestamp()
        # Expert balancedness = max load among all expert instances / mean load of all expert instances
        max_load_among_expert_instances = moe_load.max()
        min_load_among_expert_instances = moe_load.min()
        mean_load_among_expert_instances = moe_load.float().mean()
        expert_balancedness = max_load_among_expert_instances / mean_load_among_expert_instances
        self.overall_max_load_among_expert_instances.append(max_load_among_expert_instances)
        self.overall_min_load_among_expert_instances.append(min_load_among_expert_instances)
        self.overall_mean_load_among_expert_instances.append(mean_load_among_expert_instances)
        self.overall_expert_balancedness.append(expert_balancedness)

        # Accelerator balancedness = max load among all accelerators / mean load of all accelerators
        per_accelerator_aggregated_load = moe_load.sum(dim=(0, 2))
        max_load_among_accelerators = per_accelerator_aggregated_load.max()
        min_load_among_accelerators = per_accelerator_aggregated_load.min()
        mean_load_among_accelerators = per_accelerator_aggregated_load.float().mean()
        accelerator_balancedness = max_load_among_accelerators / mean_load_among_accelerators
        self.overall_max_load_among_accelerators.append(max_load_among_accelerators)
        self.overall_min_load_among_accelerators.append(min_load_among_accelerators)
        self.overall_mean_load_among_accelerators.append(mean_load_among_accelerators)
        self.overall_accelerator_balancedness.append(accelerator_balancedness)

        # Device balancedness = max load among all devices / mean load of all devices
        number_of_accelerators_per_device = torch.npu.device_count() if torch.npu.is_available() else torch.cuda.device_count()
        total_number_of_accelerators = moe_load.shape[1]
        assert total_number_of_accelerators % number_of_accelerators_per_device == 0
        number_of_devices = int(total_number_of_accelerators / number_of_accelerators_per_device)
        per_device_aggregated_load = per_accelerator_aggregated_load.reshape(number_of_devices, -1).sum(dim=1)
        max_load_among_devices = per_device_aggregated_load.max()
        min_load_among_devices = per_device_aggregated_load.min()
        mean_load_among_devices = per_device_aggregated_load.float().mean()
        device_balancedness = max_load_among_devices / mean_load_among_devices
        self.overall_max_load_among_devices.append(max_load_among_devices)
        self.overall_min_load_among_devices.append(min_load_among_devices)
        self.overall_mean_load_among_devices.append(mean_load_among_devices)
        self.overall_device_balancedness.append(device_balancedness)

        epsilon = 1.0
        # Expert max-min ratio = max load among all experts / (min load among all experts + epsilon)
        expert_max_min_ratio = max_load_among_expert_instances / (min_load_among_expert_instances + epsilon)
        self.overall_expert_max_min_ratio.append(expert_max_min_ratio)

        # Accelerator max-min ratio = max load among all accelerators / (min load among all accelerators + epsilon)
        accelerator_max_min_ratio = max_load_among_accelerators / (min_load_among_accelerators + epsilon)
        self.overall_accelerator_max_min_ratio.append(accelerator_max_min_ratio)

        # Device max-min ratio = max load among all devices / (min load among all devices + epsilon)
        device_max_min_ratio = max_load_among_devices / (min_load_among_devices + epsilon)
        self.overall_device_max_min_ratio.append(device_max_min_ratio)

        def gini_coefficient(tensor: torch.Tensor) -> torch.Tensor:
            sorted_x = tensor.sort()[0]
            n = sorted_x.numel()
            total_sum = sorted_x.sum()
            if n <= 1 or total_sum == 0:
                return torch.tensor(0.0, device=tensor.device, dtype=tensor.dtype)
            weights = torch.arange(1, n + 1, device=tensor.device, dtype=sorted_x.dtype)
            weighted_sum = (sorted_x * weights).sum()
            gini = (2 * weighted_sum) / (n * total_sum) - (n + 1) / n
            return gini
        # Expert gini index
        expert_gini_index = gini_coefficient(moe_load.flatten())
        self.overall_expert_gini_index.append(expert_gini_index)

        # Accelerator gini index
        accelerator_gini_index = gini_coefficient(per_accelerator_aggregated_load)
        self.overall_accelerator_gini_index.append(accelerator_gini_index)

        # Device gini index
        device_gini_index = gini_coefficient(per_device_aggregated_load)
        self.overall_device_gini_index.append(device_gini_index)

        self.overall_max_load_among_expert_instances_nparray = np.array(self.overall_max_load_among_expert_instances_nparray)
        self.overall_min_load_among_expert_instances_nparray = np.array(self.overall_min_load_among_expert_instances_nparray)
        self.overall_mean_load_among_expert_instances_nparray = np.array(self.overall_mean_load_among_expert_instances_nparray)
        self.overall_expert_balancedness_nparray = np.array(self.overall_expert_balancedness_nparray)
        self.overall_max_load_among_accelerators_nparray = np.array(self.overall_max_load_among_accelerators_nparray)
        self.overall_min_load_among_accelerators_nparray = np.array(self.overall_min_load_among_accelerators_nparray)
        self.overall_mean_load_among_accelerators_nparray = np.array(self.overall_mean_load_among_accelerators_nparray)
        self.overall_accelerator_balancedness_nparray = np.array(self.overall_accelerator_balancedness_nparray)
        self.overall_max_load_among_devices_nparray = np.array(self.overall_max_load_among_devices_nparray)
        self.overall_min_load_among_devices_nparray = np.array(self.overall_min_load_among_devices_nparray)
        self.overall_mean_load_among_devices_nparray = np.array(self.overall_mean_load_among_devices_nparray)
        self.overall_device_balancedness_nparray = np.array(self.overall_device_balancedness_nparray)
        self.overall_expert_max_min_ratio_nparray = np.array(self.overall_expert_max_min_ratio_nparray)
        self.overall_accelerator_max_min_ratio_nparray = np.array(self.overall_accelerator_max_min_ratio_nparray)
        self.overall_device_max_min_ratio_nparray = np.array(self.overall_device_max_min_ratio_nparray)
        self.overall_expert_gini_index_nparray = np.array(self.overall_expert_gini_index_nparray)
        self.overall_accelerator_gini_index_nparray = np.array(self.overall_accelerator_gini_index_nparray)
        self.overall_device_gini_index_nparray = np.array(self.overall_device_gini_index_nparray)

        self.overall_max_load_among_expert_instances_mean = self.overall_max_load_among_expert_instances_nparray.mean()
        self.overall_min_load_among_expert_instances_mean = self.overall_min_load_among_expert_instances_nparray.mean()
        self.overall_mean_load_among_expert_instances_mean = self.overall_mean_load_among_expert_instances_nparray.mean()
        self.overall_expert_balancedness_mean = self.overall_expert_balancedness_nparray.mean()
        self.overall_max_load_among_accelerators_mean = self.overall_max_load_among_accelerators_nparray.mean()
        self.overall_min_load_among_accelerators_mean = self.overall_min_load_among_accelerators_nparray.mean()
        self.overall_mean_load_among_accelerators_mean = self.overall_mean_load_among_accelerators_nparray.mean()
        self.overall_accelerator_balancedness_mean = self.overall_accelerator_balancedness_nparray.mean()
        self.overall_max_load_among_devices_mean = self.overall_max_load_among_devices_nparray.mean()
        self.overall_min_load_among_devices_mean = self.overall_min_load_among_devices_nparray.mean()
        self.overall_mean_load_among_devices_mean = self.overall_mean_load_among_devices_nparray.mean()
        self.overall_device_balancedness_mean = self.overall_device_balancedness_nparray.mean()
        self.overall_expert_max_min_ratio_mean = self.overall_expert_max_min_ratio_nparray.mean()
        self.overall_accelerator_max_min_ratio_mean = self.overall_accelerator_max_min_ratio_nparray.mean()
        self.overall_device_max_min_ratio_mean = self.overall_device_max_min_ratio_nparray.mean()
        self.overall_expert_gini_index_mean = self.overall_expert_gini_index_nparray.mean()
        self.overall_accelerator_gini_index_mean = self.overall_accelerator_gini_index_nparray.mean()
        self.overall_device_gini_index_mean = self.overall_device_gini_index_nparray.mean()

        self.overall_max_load_among_expert_instances_max = self.overall_max_load_among_expert_instances_nparray.max()
        self.overall_min_load_among_expert_instances_max = self.overall_min_load_among_expert_instances_nparray.max()
        self.overall_mean_load_among_expert_instances_max = self.overall_mean_load_among_expert_instances_nparray.max()
        self.overall_expert_balancedness_max = self.overall_expert_balancedness_nparray.max()
        self.overall_max_load_among_accelerators_max = self.overall_max_load_among_accelerators_nparray.max()
        self.overall_min_load_among_accelerators_max = self.overall_min_load_among_accelerators_nparray.max()
        self.overall_mean_load_among_accelerators_max = self.overall_mean_load_among_accelerators_nparray.max()
        self.overall_accelerator_balancedness_max = self.overall_accelerator_balancedness_nparray.max()
        self.overall_max_load_among_devices_max = self.overall_max_load_among_devices_nparray.max()
        self.overall_min_load_among_devices_max = self.overall_min_load_among_devices_nparray.max()
        self.overall_mean_load_among_devices_max = self.overall_mean_load_among_devices_nparray.max()
        self.overall_device_balancedness_max = self.overall_device_balancedness_nparray.max()
        self.overall_expert_max_min_ratio_max = self.overall_expert_max_min_ratio_nparray.max()
        self.overall_accelerator_max_min_ratio_max = self.overall_accelerator_max_min_ratio_nparray.max()
        self.overall_device_max_min_ratio_max = self.overall_device_max_min_ratio_nparray.max()
        self.overall_expert_gini_index_max = self.overall_expert_gini_index_nparray.max()
        self.overall_accelerator_gini_index_max = self.overall_accelerator_gini_index_nparray.max()
        self.overall_device_gini_index_max = self.overall_device_gini_index_nparray.max()

        self.overall_max_load_among_expert_instances_min = self.overall_max_load_among_expert_instances_nparray.min()
        self.overall_min_load_among_expert_instances_min = self.overall_min_load_among_expert_instances_nparray.min()
        self.overall_mean_load_among_expert_instances_min = self.overall_mean_load_among_expert_instances_nparray.min()
        self.overall_expert_balancedness_min = self.overall_expert_balancedness_nparray.min()
        self.overall_max_load_among_accelerators_min = self.overall_max_load_among_accelerators_nparray.min()
        self.overall_min_load_among_accelerators_min = self.overall_min_load_among_accelerators_nparray.min()
        self.overall_mean_load_among_accelerators_min = self.overall_mean_load_among_accelerators_nparray.min()
        self.overall_accelerator_balancedness_min = self.overall_accelerator_balancedness_nparray.min()
        self.overall_max_load_among_devices_min = self.overall_max_load_among_devices_nparray.min()
        self.overall_min_load_among_devices_min = self.overall_min_load_among_devices_nparray.min()
        self.overall_mean_load_among_devices_min = self.overall_mean_load_among_devices_nparray.min()
        self.overall_device_balancedness_min = self.overall_device_balancedness_nparray.min()
        self.overall_expert_max_min_ratio_min = self.overall_expert_max_min_ratio_nparray.min()
        self.overall_accelerator_max_min_ratio_min = self.overall_accelerator_max_min_ratio_nparray.min()
        self.overall_device_max_min_ratio_min = self.overall_device_max_min_ratio_nparray.min()
        self.overall_expert_gini_index_min = self.overall_expert_gini_index_nparray.min()
        self.overall_accelerator_gini_index_min = self.overall_accelerator_gini_index_nparray.min()
        self.overall_device_gini_index_min = self.overall_device_gini_index_nparray.min()

        balancedness_report = """
{} === BL REP ===
CTIM|TRGN|ITER={}|{}|{}
MAXEL|MINEL|MEANEL|EB={}|{}|{}|{}
MAXAL|MINAL|MEANAL|AB={}|{}|{}|{}
MAXDL|MINDL|MEANDL|DB={}|{}|{}|{}
ND|TNA|NAPD={}|{}|{}
EMMR|AMMR|DMMR={}|{}|{}
EGI|AGI|DGI={}|{}|{}
=== OVERALL STATS ===
TABLE: MEAN | MAX | MIN
OMAXEL={}|{}|{}
OMINEL={}|{}|{}
OMEANEL={}|{}|{}
OEB={}|{}|{}
OMAXAL={}|{}|{}
OMINAL={}|{}|{}
OMEANAL={}|{}|{}
OAB={}|{}|{}
OMAXDL={}|{}|{}
OMINDL={}|{}|{}
OMEANDL={}|{}|{}
ODB={}|{}|{}
OEMMR={}|{}|{}
OAMMR={}|{}|{}
ODMMR={}|{}|{}
OEGI={}|{}|{}
OAGI={}|{}|{}
ODGI={}|{}|{}
=== End BL REP ===
ELPS TIME: {}

"""
        elapsed_time = time.perf_counter() - start_time
        completed_balancedness_report = balancedness_report.format(MARKER,
                                                                   current_timestamp,
                                                                   trigger_note,
                                                                   iteration,
                                                                   max_load_among_expert_instances.item(),
                                                                   min_load_among_expert_instances.item(),
                                                                   mean_load_among_expert_instances.item(),
                                                                   expert_balancedness.item(),
                                                                   max_load_among_accelerators.item(),
                                                                   min_load_among_accelerators.item(),
                                                                   mean_load_among_accelerators.item(),
                                                                   accelerator_balancedness.item(),
                                                                   max_load_among_devices.item(),
                                                                   min_load_among_devices.item(),
                                                                   mean_load_among_devices.item(),
                                                                   device_balancedness.item(),
                                                                   number_of_devices,
                                                                   total_number_of_accelerators,
                                                                   number_of_accelerators_per_device,
                                                                   expert_max_min_ratio.item(),
                                                                   accelerator_max_min_ratio.item(),
                                                                   device_max_min_ratio.item(),
                                                                   expert_gini_index.item(),
                                                                   accelerator_gini_index.item(),
                                                                   device_gini_index.item(),
                                                                   self.overall_max_load_among_expert_instances_mean,
                                                                   self.overall_max_load_among_expert_instances_max,
                                                                   self.overall_max_load_among_expert_instances_min,
                                                                   self.overall_min_load_among_expert_instances_mean,
                                                                   self.overall_min_load_among_expert_instances_max,
                                                                   self.overall_min_load_among_expert_instances_min,
                                                                   self.overall_mean_load_among_expert_instances_mean,
                                                                   self.overall_mean_load_among_expert_instances_max,
                                                                   self.overall_mean_load_among_expert_instances_min,
                                                                   self.overall_expert_balancedness_mean,
                                                                   self.overall_expert_balancedness_max,
                                                                   self.overall_expert_balancedness_min,
                                                                   self.overall_max_load_among_accelerators_mean,
                                                                   self.overall_max_load_among_accelerators_max,
                                                                   self.overall_max_load_among_accelerators_min,
                                                                   self.overall_min_load_among_accelerators_mean,
                                                                   self.overall_min_load_among_accelerators_max,
                                                                   self.overall_min_load_among_accelerators_min,
                                                                   self.overall_mean_load_among_accelerators_mean,
                                                                   self.overall_mean_load_among_accelerators_max,
                                                                   self.overall_mean_load_among_accelerators_min,
                                                                   self.overall_accelerator_balancedness_mean,
                                                                   self.overall_accelerator_balancedness_max,
                                                                   self.overall_accelerator_balancedness_min,
                                                                   self.overall_max_load_among_devices_mean,
                                                                   self.overall_max_load_among_devices_max,
                                                                   self.overall_max_load_among_devices_min,
                                                                   self.overall_min_load_among_devices_mean,
                                                                   self.overall_min_load_among_devices_max,
                                                                   self.overall_min_load_among_devices_min,
                                                                   self.overall_mean_load_among_devices_mean,
                                                                   self.overall_mean_load_among_devices_max,
                                                                   self.overall_mean_load_among_devices_min,
                                                                   self.overall_device_balancedness_mean,
                                                                   self.overall_device_balancedness_max,
                                                                   self.overall_device_balancedness_min,
                                                                   self.overall_expert_max_min_ratio_mean,
                                                                   self.overall_expert_max_min_ratio_max,
                                                                   self.overall_expert_max_min_ratio_min,
                                                                   self.overall_accelerator_max_min_ratio_mean,
                                                                   self.overall_accelerator_max_min_ratio_max,
                                                                   self.overall_accelerator_max_min_ratio_min,
                                                                   self.overall_device_max_min_ratio_mean,
                                                                   self.overall_device_max_min_ratio_max,
                                                                   self.overall_device_max_min_ratio_min,
                                                                   self.overall_expert_gini_index_mean,
                                                                   self.overall_expert_gini_index_max,
                                                                   self.overall_expert_gini_index_min,
                                                                   self.overall_accelerator_gini_index_mean,
                                                                   self.overall_accelerator_gini_index_max,
                                                                   self.overall_accelerator_gini_index_min,
                                                                   self.overall_device_gini_index_mean,
                                                                   self.overall_device_gini_index_max,
                                                                   self.overall_device_gini_index_min,
                                                                   elapsed_time)
        if True and self.rank_id == 0: logger.info(completed_balancedness_report)

        return {"timestamp": current_timestamp,
                "trigger_note": trigger_note,
                "iteration": iteration,
                "max_load_among_expert_instances": max_load_among_expert_instances,
                "min_load_among_expert_instances": min_load_among_expert_instances,
                "mean_load_among_expert_instances": mean_load_among_expert_instances,
                "expert_balancedness": expert_balancedness,
                "max_load_among_accelerators": max_load_among_accelerators,
                "min_load_among_accelerators": min_load_among_accelerators,
                "mean_load_among_accelerators": mean_load_among_accelerators,
                "accelerator_balancedness": accelerator_balancedness,
                "max_load_among_devices": max_load_among_devices,
                "min_load_among_devices": min_load_among_devices,
                "mean_load_among_devices": mean_load_among_devices,
                "device_balancedness": device_balancedness,
                "number_of_devices": number_of_devices,
                "total_number_of_accelerators": total_number_of_accelerators,
                "number_of_accelerators_per_device": number_of_accelerators_per_device,
                "expert_max_min_ratio": expert_max_min_ratio,
                "accelerator_max_min_ratio": accelerator_max_min_ratio,
                "device_max_min_ratio": device_max_min_ratio,
                "expert_gini_index": expert_gini_index,
                "accelerator_gini_index": accelerator_gini_index,
                "device_gini_index": device_gini_index,
                "overall_max_load_among_expert_instances_mean": self.overall_max_load_among_expert_instances_mean,
                "overall_min_load_among_expert_instances_mean": self.overall_min_load_among_expert_instances_mean,
                "overall_mean_load_among_expert_instances_mean": self.overall_mean_load_among_expert_instances_mean,
                "overall_expert_balancedness_mean": self.overall_expert_balancedness_mean,
                "overall_max_load_among_accelerators_mean": self.overall_max_load_among_accelerators_mean,
                "overall_min_load_among_accelerators_mean": self.overall_min_load_among_accelerators_mean,
                "overall_mean_load_among_accelerators_mean": self.overall_mean_load_among_accelerators_mean,
                "overall_accelerator_balancedness_mean": self.overall_accelerator_balancedness_mean,
                "overall_max_load_among_devices_mean": self.overall_max_load_among_devices_mean,
                "overall_min_load_among_devices_mean": self.overall_min_load_among_devices_mean,
                "overall_mean_load_among_devices_mean": self.overall_mean_load_among_devices_mean,
                "overall_device_balancedness_mean": self.overall_device_balancedness_mean,
                "overall_expert_max_min_ratio_mean": self.overall_expert_max_min_ratio_mean,
                "overall_accelerator_max_min_ratio_mean": self.overall_accelerator_max_min_ratio_mean,
                "overall_device_max_min_ratio_mean": self.overall_device_max_min_ratio_mean,
                "overall_expert_gini_index_mean": self.overall_expert_gini_index_mean,
                "overall_accelerator_gini_index_mean": self.overall_accelerator_gini_index_mean,
                "overall_device_gini_index_mean": self.overall_device_gini_index_mean,
                "overall_max_load_among_expert_instances_max": self.overall_max_load_among_expert_instances_max,
                "overall_min_load_among_expert_instances_max": self.overall_min_load_among_expert_instances_max,
                "overall_mean_load_among_expert_instances_max": self.overall_mean_load_among_expert_instances_max,
                "overall_expert_balancedness_max": self.overall_expert_balancedness_max,
                "overall_max_load_among_accelerators_max": self.overall_max_load_among_accelerators_max,
                "overall_min_load_among_accelerators_max": self.overall_min_load_among_accelerators_max,
                "overall_mean_load_among_accelerators_max": self.overall_mean_load_among_accelerators_max,
                "overall_accelerator_balancedness_max": self.overall_accelerator_balancedness_max,
                "overall_max_load_among_devices_max": self.overall_max_load_among_devices_max,
                "overall_min_load_among_devices_max": self.overall_min_load_among_devices_max,
                "overall_mean_load_among_devices_max": self.overall_mean_load_among_devices_max,
                "overall_device_balancedness_max": self.overall_device_balancedness_max,
                "overall_expert_max_min_ratio_max": self.overall_expert_max_min_ratio_max,
                "overall_accelerator_max_min_ratio_max": self.overall_accelerator_max_min_ratio_max,
                "overall_device_max_min_ratio_max": self.overall_device_max_min_ratio_max,
                "overall_expert_gini_index_max": self.overall_expert_gini_index_max,
                "overall_accelerator_gini_index_max": self.overall_accelerator_gini_index_max,
                "overall_device_gini_index_max": self.overall_device_gini_index_max,
                "overall_max_load_among_expert_instances_min": self.overall_max_load_among_expert_instances_min,
                "overall_min_load_among_expert_instances_min": self.overall_min_load_among_expert_instances_min,
                "overall_mean_load_among_expert_instances_min": self.overall_mean_load_among_expert_instances_min,
                "overall_expert_balancedness_min": self.overall_expert_balancedness_min,
                "overall_max_load_among_accelerators_min": self.overall_max_load_among_accelerators_min,
                "overall_min_load_among_accelerators_min": self.overall_min_load_among_accelerators_min,
                "overall_mean_load_among_accelerators_min": self.overall_mean_load_among_accelerators_min,
                "overall_accelerator_balancedness_min": self.overall_accelerator_balancedness_min,
                "overall_max_load_among_devices_min": self.overall_max_load_among_devices_min,
                "overall_min_load_among_devices_min": self.overall_min_load_among_devices_min,
                "overall_mean_load_among_devices_min": self.overall_mean_load_among_devices_min,
                "overall_device_balancedness_min": self.overall_device_balancedness_min,
                "overall_expert_max_min_ratio_min": self.overall_expert_max_min_ratio_min,
                "overall_accelerator_max_min_ratio_min": self.overall_accelerator_max_min_ratio_min,
                "overall_device_max_min_ratio_min": self.overall_device_max_min_ratio_min,
                "overall_expert_gini_index_min": self.overall_expert_gini_index_min,
                "overall_accelerator_gini_index_min": self.overall_accelerator_gini_index_min,
                "overall_device_gini_index_min": self.overall_device_gini_index_min,
                "elapsed_time": elapsed_time}

    def warm_up_eplb(self):
        self.shared_dict["expert_maps"] = self.adaptor.get_global_expert_map()
        self.compute_and_set_moe_load()

        src_tensor = torch.empty((1,), device=self.device)

        comm_op_list = []

        for dst_rank in range(self.world_size):
            if dst_rank == self.rank_id:
                continue
            comm_op_list.append(dist.P2POp(dist.isend, src_tensor, dst_rank, group=self.comm_group.device_group))

        for src_rank in range(self.world_size):
            if src_rank == self.rank_id:
                continue
            comm_op_list.append(dist.P2POp(dist.irecv, src_tensor, src_rank, group=self.comm_group.device_group))
        if comm_op_list:
            reqs = dist.batch_isend_irecv(comm_op_list)

        for req in reqs:
            req.wait()

    def shutdown(self):
        """
        Clean up the EPLB process.
        """
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
            logger.info("[ModelRunner] EPLB process terminated")
