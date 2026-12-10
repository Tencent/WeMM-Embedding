import copy
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoTokenizer
from .chat_template import DEFAULT_QWEN3_OMNI_CHAT_TEMPLATE
IGNORE_INDEX = -100
_OMNI_PROCESSOR_CACHE = {}

def _freeze_cache_value(value):
    if isinstance(value, dict):
        return tuple(sorted(((k, _freeze_cache_value(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return tuple((_freeze_cache_value(v) for v in value))
    if isinstance(value, set):
        return tuple(sorted((_freeze_cache_value(v) for v in value)))
    return value

def get_rope_index_qwen3_5(spatial_merge_size=2, input_ids=None, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None, attention_mask=None, image_token_id=248056, video_token_id=248057, vision_start_token_id=248053):
    del second_per_grid_ts
    if input_ids is None:
        raise ValueError('input_ids must not be None')
    device = input_ids.device
    dtype = input_ids.dtype
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
        video_grid_thw = video_grid_thw.clone()
        video_grid_thw[:, 0] = 1
    image_grid_thw_list = image_grid_thw.tolist() if image_grid_thw is not None else []
    video_grid_thw_list = video_grid_thw.tolist() if video_grid_thw is not None else []
    if image_grid_thw is not None or video_grid_thw is not None:
        total_input_ids = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(total_input_ids)
        attention_mask = attention_mask.to(device)
        position_ids = torch.zeros(3, total_input_ids.shape[0], total_input_ids.shape[1], dtype=dtype, device=device)
        image_index, video_index = (0, 0)
        mrope_position_deltas = []
        for batch_idx, sample_input_ids in enumerate(total_input_ids):
            valid_mask = attention_mask[batch_idx] == 1
            sample_input_ids = sample_input_ids[valid_mask]
            vision_start_indices = torch.argwhere(sample_input_ids == vision_start_token_id).squeeze(1)
            if vision_start_indices.numel() > 0:
                vision_tokens = sample_input_ids[vision_start_indices + 1]
            else:
                vision_tokens = sample_input_ids.new_empty((0,))
            image_nums = (vision_tokens == image_token_id).sum().item()
            video_nums = (vision_tokens == video_token_id).sum().item()
            input_tokens = sample_input_ids.tolist()
            llm_pos_ids_list = []
            st = 0
            remain_images, remain_videos = (image_nums, video_nums)
            for _ in range(image_nums + video_nums):
                if remain_images > 0 and image_token_id in input_tokens:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if remain_videos > 0 and video_token_id in input_tokens:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1
                if ed_image < ed_video:
                    t, h, w = image_grid_thw_list[image_index]
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t, h, w = video_grid_thw_list[video_index]
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_grid_t = int(t)
                llm_grid_h = int(h) // spatial_merge_size
                llm_grid_w = int(w) // spatial_merge_size
                text_len = ed - st
                st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
                if text_len > 0:
                    text_pos_ids = torch.arange(text_len, device=device, dtype=dtype).view(1, -1).expand(3, -1) + st_idx
                    llm_pos_ids_list.append(text_pos_ids)
                t_index = torch.arange(llm_grid_t, device=device, dtype=dtype).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
                h_index = torch.arange(llm_grid_h, device=device, dtype=dtype).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                w_index = torch.arange(llm_grid_w, device=device, dtype=dtype).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
                vision_pos_ids = torch.stack([t_index, h_index, w_index]) + text_len + st_idx
                llm_pos_ids_list.append(vision_pos_ids)
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w
            if st < len(input_tokens):
                text_len = len(input_tokens) - st
                st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
                text_pos_ids = torch.arange(text_len, device=device, dtype=dtype).view(1, -1).expand(3, -1) + st_idx
                llm_pos_ids_list.append(text_pos_ids)
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[:, batch_idx, valid_mask] = llm_positions.to(device)
            mrope_position_deltas.append(llm_positions.max() + 1 - total_input_ids.shape[1])
        mrope_position_deltas = torch.stack(mrope_position_deltas).to(device=device, dtype=dtype).unsqueeze(1)
        return (position_ids, mrope_position_deltas)
    if attention_mask is not None:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(device)
        max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
        mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
    else:
        position_ids = torch.arange(input_ids.shape[1], device=device, dtype=dtype).view(1, 1, -1).expand(3, input_ids.shape[0], -1)
        mrope_position_deltas = torch.zeros((input_ids.shape[0], 1), device=device, dtype=dtype)
    return (position_ids, mrope_position_deltas)

def split_into_groups_3vl(counts, groups, second_per_grid_ts=None):
    result = []
    if second_per_grid_ts is None:
        for count, g in zip(counts, groups):
            g = int(g)
            base = count // g
            remainder = count % g
            if remainder == 0:
                group_list = [base] * g
            else:
                group_list = [base] * g
                step = float(g) / float(remainder)
                for i in range(1, remainder + 1):
                    position = i * step
                    index = int(np.floor(position)) - 1
                    if index >= g:
                        index = g - 1
                    group_list[index] += 1
            result.append(group_list)
    else:
        for count, g, second in zip(counts, groups, second_per_grid_ts):
            count = int(count)
            g = int(g)
            if g <= 0:
                result.append([])
                continue
            boundary_positions = torch.floor(torch.arange(1, g, dtype=torch.float32) * float(second)).long()
            boundary_positions = torch.clamp(boundary_positions, min=0, max=count)
            boundaries = [0, *boundary_positions.tolist(), count]
            group_list = [int(boundaries[idx + 1]) - int(boundaries[idx]) for idx in range(g)]
            assert all((int(item) >= 0 for item in group_list)), 'Negative group under count={}, g={}, second={}, groups={}'.format(count, g, second, group_list)
            assert sum(group_list) == count, 'Strange count under count={}, g={}, second={}, groups={}'.format(count, g, second, group_list)
            result.append(group_list)
    return result

def _as_conversation_batches(conversations):
    if not conversations:
        return []
    if isinstance(conversations[0], dict):
        return [conversations]
    return conversations

def extract_omni_vision_info(conversations):
    media_infos = []
    for conversation in _as_conversation_batches(conversations):
        for message in conversation:
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for ele in content:
                if not isinstance(ele, dict):
                    continue
                item_type = ele.get('type', 'text')
                if item_type in ('image', 'image_url', 'video', 'video_audio', 'audio'):
                    media_infos.append(ele)
                elif item_type == 'multi_images':
                    images = ele.get('images', ele.get('multi_images'))
                    if isinstance(images, Sequence) and (not isinstance(images, (str, bytes, bytearray))):
                        media_infos.extend(({'type': 'image', 'image': image} for image in images))
    return media_infos

def process_omni_vision_info(conversations, return_video_kwargs=False, return_video_metadata=False, image_patch_size=14, return_audio_info=False):
    normalized_conversations = []
    audio_infos = []
    for conversation in _as_conversation_batches(conversations):
        conversation_copy = []
        for message in copy.deepcopy(conversation):
            content = message.get('content')
            if not isinstance(content, list):
                conversation_copy.append(message)
                continue
            new_content = []
            for ele in content:
                if not isinstance(ele, dict):
                    new_content.append(ele)
                    continue
                item_type = ele.get('type', 'text')
                if item_type == 'video_audio':
                    video_ele = dict(ele)
                    video_ele['type'] = 'video'
                    new_content.append(video_ele)
                    audio_infos.append(ele)
                elif item_type == 'audio':
                    audio_infos.append(ele)
                elif item_type == 'multi_images':
                    images = ele.get('images', ele.get('multi_images'))
                    if not isinstance(images, Sequence) or isinstance(images, (str, bytes, bytearray)):
                        raise TypeError('`multi_images` item must contain an image sequence.')
                    for image in images:
                        image_ele = dict(ele)
                        image_ele.pop('images', None)
                        image_ele.pop('multi_images', None)
                        image_ele['type'] = 'image'
                        image_ele['image'] = image
                        new_content.append(image_ele)
                else:
                    new_content.append(ele)
            message['content'] = new_content
            conversation_copy.append(message)
        normalized_conversations.append(conversation_copy)
    if len(normalized_conversations) == 1:
        normalized_conversations = normalized_conversations[0]
    outputs = process_vision_info(normalized_conversations, return_video_kwargs=return_video_kwargs, return_video_metadata=return_video_metadata, image_patch_size=image_patch_size)
    if return_audio_info:
        if return_video_kwargs:
            images, videos, video_kwargs = outputs
            return (images, videos, audio_infos, video_kwargs)
        images, videos = outputs
        return (images, videos, audio_infos)
    return outputs

class Qwen3VLOmniProcessor(object):

    def __init__(self, pretrained_model_name_or_path, image_token='<image>', video_token='<video>', video_audio_token='<video_audio>', multi_images_token='<multi_images>', audio_token='<audio>', min_pixels=None, max_pixels=None, total_pixels=24576 * 32 * 32, default_sample_fps=1, default_audio_sample_fps=1, max_token_length=48000, enable_thinking=None, second_per_window=0.5, enable_video_timestamps=False, enable_audio_timestamps=False, continuous_video_timestamps=False, continuous_audio_timestamps=False, continuous_media_timestamps=False, timestamp_format='{:.1f} seconds ', chat_template=DEFAULT_QWEN3_OMNI_CHAT_TEMPLATE, enable_internal_audio_processor=True, audio_processor_name_or_path=None, audio_processor_kwargs=None, audio_sampling_rate=16000, audio_chunk_length=30):
        from transformers import Qwen3VLProcessor as Qwen3VisionProcessor
        self.image_token = image_token
        self.video_token = video_token
        self.video_audio_token = video_audio_token
        self.multi_images_token = multi_images_token
        self.audio_token = audio_token
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.default_sample_fps = default_sample_fps
        self.default_audio_sample_fps = default_audio_sample_fps
        self.max_token_length = max_token_length
        self.enable_thinking = enable_thinking
        self.second_per_window = second_per_window
        self.enable_video_timestamps = enable_video_timestamps
        self.enable_audio_timestamps = enable_audio_timestamps
        self.continuous_media_timestamps = continuous_media_timestamps
        self.continuous_video_timestamps = continuous_video_timestamps or continuous_media_timestamps
        self.continuous_audio_timestamps = continuous_audio_timestamps or continuous_media_timestamps
        self.timestamp_format = timestamp_format
        self.enable_internal_audio_processor = enable_internal_audio_processor
        self.audio_processor_name_or_path = audio_processor_name_or_path
        self.audio_processor_kwargs = dict(audio_processor_kwargs or {})
        self.audio_sampling_rate = int(audio_sampling_rate)
        self.audio_chunk_length = int(audio_chunk_length)
        self._audio_signal_processor = None
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path)
        self.processor = Qwen3VisionProcessor.from_pretrained(pretrained_model_name_or_path)
        if chat_template is not None:
            self.tokenizer.chat_template = chat_template
            self.processor.chat_template = chat_template
        self.im_start_id = self.tokenizer.convert_tokens_to_ids('<|im_start|>')
        self.im_end_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')

    @staticmethod
    def _coerce_optional_bool(value, field_name):
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {'1', 'true', 'yes', 'y', 'on'}:
                return True
            if normalized in {'0', 'false', 'no', 'n', 'off'}:
                return False
        raise ValueError('`{}` must be a boolean-compatible value, got {!r}.'.format(field_name, value))

    def _resolve_runtime_timestamp_settings(self, enable_video_timestamps=None, enable_audio_timestamps=None, continuous_media_timestamps=None, continuous_video_timestamps=None, continuous_audio_timestamps=None):
        resolved_enable_video_timestamps = bool(self.enable_video_timestamps)
        resolved_enable_audio_timestamps = bool(self.enable_audio_timestamps)
        resolved_video_timestamps = bool(self.continuous_video_timestamps)
        resolved_audio_timestamps = bool(self.continuous_audio_timestamps)
        enable_video_override = self._coerce_optional_bool(enable_video_timestamps, 'enable_video_timestamps')
        if enable_video_override is not None:
            resolved_enable_video_timestamps = enable_video_override
        enable_audio_override = self._coerce_optional_bool(enable_audio_timestamps, 'enable_audio_timestamps')
        if enable_audio_override is not None:
            resolved_enable_audio_timestamps = enable_audio_override
        media_override = self._coerce_optional_bool(continuous_media_timestamps, 'continuous_media_timestamps')
        if media_override is not None:
            resolved_video_timestamps = media_override
            resolved_audio_timestamps = media_override
        video_override = self._coerce_optional_bool(continuous_video_timestamps, 'continuous_video_timestamps')
        if video_override is not None:
            resolved_video_timestamps = video_override
        audio_override = self._coerce_optional_bool(continuous_audio_timestamps, 'continuous_audio_timestamps')
        if audio_override is not None:
            resolved_audio_timestamps = audio_override
        return {'enable_video_timestamps': resolved_enable_video_timestamps, 'enable_audio_timestamps': resolved_enable_audio_timestamps, 'continuous_video_timestamps': resolved_video_timestamps, 'continuous_audio_timestamps': resolved_audio_timestamps, 'timestamp_format': self.timestamp_format}

    def _pop_runtime_timestamp_settings(self, kwargs):
        runtime_kwargs = dict(kwargs or {})
        resolved_timestamp_settings = self._resolve_runtime_timestamp_settings(enable_video_timestamps=runtime_kwargs.pop('enable_video_timestamps', None), enable_audio_timestamps=runtime_kwargs.pop('enable_audio_timestamps', None), continuous_media_timestamps=runtime_kwargs.pop('continuous_media_timestamps', None), continuous_video_timestamps=runtime_kwargs.pop('continuous_video_timestamps', None), continuous_audio_timestamps=runtime_kwargs.pop('continuous_audio_timestamps', None))
        return (runtime_kwargs, resolved_timestamp_settings)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, audio_lengths=None, return_dict=False, return_messages=False, return_render_plan=False, **kwargs):
        kwargs, resolved_timestamp_settings = self._pop_runtime_timestamp_settings(kwargs)
        normalized_messages = self._normalize_messages(messages)
        _, resolved_audio_lengths = self._maybe_build_audio_inputs(normalized_messages, audio_feature=None, audio_lengths=audio_lengths, require_audio_feature=False)
        formatted_messages, render_plan = self._prepare_messages(normalized_messages, fallback_audio_lengths=resolved_audio_lengths)
        normalized_audio_lengths = self._collect_audio_lengths(render_plan)
        processor_rendered = self._processor_apply_chat_template(formatted_messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)
        rendered = processor_rendered
        if not tokenize:
            rendered = self._restore_video_audio_chat_placeholders(processor_rendered, render_plan)
        if return_dict:
            return {'text': rendered, 'processor_text': processor_rendered, 'messages': formatted_messages, 'render_plan': render_plan, 'audio_lengths': normalized_audio_lengths, 'resolved_timestamp_settings': resolved_timestamp_settings}
        extras = [rendered]
        if return_messages:
            extras.append(formatted_messages)
        if return_render_plan:
            extras.append(render_plan)
        if len(extras) == 1:
            return rendered
        return tuple(extras)

    def __call__(self, text=None, images=None, videos=None, messages=None, audio_feature=None, audio_lengths=None, add_generation_prompt=False, build_labels=False, return_position_ids=True, return_tensors='pt', do_resize=False, do_sample_frames=False, enable_video_timestamps=None, enable_audio_timestamps=None, continuous_media_timestamps=None, continuous_video_timestamps=None, continuous_audio_timestamps=None, **kwargs):
        if messages is None:
            outputs = self.processor(text=text, images=images, videos=videos, return_tensors=return_tensors, do_resize=do_resize, do_sample_frames=do_sample_frames, **kwargs)
            if audio_feature is not None:
                outputs['audio_feature'] = audio_feature
            if audio_lengths is not None:
                outputs['audio_lengths'] = self._normalize_audio_lengths(audio_lengths)
            return outputs
        if return_tensors not in (None, 'pt'):
            raise NotImplementedError("Only return_tensors=None/'pt' is supported for omni conversation processing.")
        rendered = self.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, audio_lengths=audio_lengths, return_dict=True, enable_video_timestamps=enable_video_timestamps, enable_audio_timestamps=enable_audio_timestamps, continuous_media_timestamps=continuous_media_timestamps, continuous_video_timestamps=continuous_video_timestamps, continuous_audio_timestamps=continuous_audio_timestamps)
        text_format = rendered.get('processor_text', rendered['text'])
        formatted_messages = rendered['messages']
        render_plan = rendered['render_plan']
        normalized_audio_lengths = rendered['audio_lengths']
        resolved_timestamp_settings = rendered['resolved_timestamp_settings']
        audio_feature, normalized_audio_lengths = self._maybe_build_audio_inputs(self._normalize_messages(messages), audio_feature=audio_feature, audio_lengths=normalized_audio_lengths, require_audio_feature=audio_feature is None)
        images_data, videos_data, video_metadatas, video_kwargs = self._process_vision_inputs(formatted_messages)
        processor_video_kwargs = dict(video_kwargs or {})
        processor_video_kwargs.pop('do_resize', None)
        processor_video_kwargs.pop('do_sample_frames', None)
        conversations_outputs = self.processor(text=[text_format], images=images_data, videos=videos_data, video_metadata=video_metadatas, return_tensors='pt', do_resize=do_resize, do_sample_frames=do_sample_frames, **processor_video_kwargs)
        input_id = []
        target = []
        image_cursor = 0
        video_cursor = 0
        running_video_time = 0.0
        for conv, conv_plan in zip(formatted_messages, render_plan):
            role = conv['role']
            local_images = self._slice_media(images_data, image_cursor, conv_plan['image_count'])
            local_videos = self._slice_media(videos_data, video_cursor, conv_plan['video_count'])
            local_video_metadatas = self._slice_media(video_metadatas, video_cursor, conv_plan['video_count'])
            image_cursor += conv_plan['image_count']
            video_cursor += conv_plan['video_count']
            conv_text = self._render_message_fragment(conv)
            conv_outputs = self.processor(text=[conv_text], images=local_images, videos=local_videos, video_metadata=local_video_metadatas, return_tensors='pt', do_resize=do_resize, do_sample_frames=do_sample_frames)
            decoded_text = self._get_tokenizer().decode(conv_outputs['input_ids'][0], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            decoded_text, running_video_time = self._finalize_decoded_text(decoded_text=decoded_text, conv_plan=conv_plan, conv_outputs=conv_outputs, video_metadatas=local_video_metadatas, running_video_time=running_video_time, continuous_video_timestamps=resolved_timestamp_settings['continuous_video_timestamps'], continuous_audio_timestamps=resolved_timestamp_settings['continuous_audio_timestamps'], enable_video_timestamps=resolved_timestamp_settings['enable_video_timestamps'], enable_audio_timestamps=resolved_timestamp_settings['enable_audio_timestamps'])
            encode_id = self._get_tokenizer()(decoded_text, add_special_tokens=False)['input_ids']
            input_id += encode_id
        if len(input_id) > self.max_token_length:
            raise ValueError('Token Length {} > MAX: {}'.format(len(input_id), self.max_token_length))
        input_ids = torch.tensor(input_id).unsqueeze(0).long()
        conversations_outputs['input_ids'] = input_ids
        conversations_outputs['attention_mask'] = torch.ones_like(input_ids)
        if audio_feature is not None:
            conversations_outputs['audio_feature'] = audio_feature
        if normalized_audio_lengths:
            conversations_outputs['audio_lengths'] = normalized_audio_lengths
        if return_position_ids:
            grid_thw = conversations_outputs.get('image_grid_thw')
            if grid_thw is not None and (not isinstance(grid_thw, Sequence)):
                grid_thw = [grid_thw]
            video_grid_thw = conversations_outputs.get('video_grid_thw')
            if video_grid_thw is not None and (not isinstance(video_grid_thw, Sequence)):
                video_grid_thw = [video_grid_thw]
            position_ids, _ = get_rope_index_qwen3_5(getattr(self.processor.image_processor, 'merge_size', 2), conversations_outputs['input_ids'], image_grid_thw=torch.cat(grid_thw, dim=0) if grid_thw else None, video_grid_thw=torch.cat(video_grid_thw, dim=0) if video_grid_thw else None, second_per_grid_ts=None)
            conversations_outputs['position_ids'] = position_ids
        self._validate_final_modal_tokens(outputs=conversations_outputs, input_id=input_id, audio_feature=audio_feature, audio_lengths=normalized_audio_lengths)
        return conversations_outputs

    @staticmethod
    def _extract_message_level_extras(conv):
        if not isinstance(conv, Mapping):
            return {}
        extras = {}
        for key, value in conv.items():
            if key in {'role', 'from', 'content', 'value'}:
                continue
            extras[key] = copy.deepcopy(value)
        return extras

    def _normalize_messages(self, messages):
        normalized_messages = []
        for conv in copy.deepcopy(messages):
            role = conv['role'] if 'role' in conv else conv['from']
            raw_content = conv['content'] if 'content' in conv else conv['value']
            role = self._normalize_role(role)
            content = self._normalize_message_content(raw_content)
            normalized_message = {'role': role, 'content': content}
            normalized_message.update(self._extract_message_level_extras(conv))
            normalized_messages.append(normalized_message)
        return normalized_messages

    def _normalize_message_content(self, raw_content):
        if isinstance(raw_content, str):
            return [{'type': 'text', 'text': raw_content}]
        if not isinstance(raw_content, Sequence) or isinstance(raw_content, (str, bytes, bytearray)):
            raise TypeError('Unsupported message content type: {!r}'.format(type(raw_content)))
        content = []
        for item in raw_content:
            if isinstance(item, str):
                content.append({'type': 'text', 'text': item})
                continue
            if not isinstance(item, dict):
                content.append({'type': 'text', 'text': str(item)})
                continue
            item_type = item.get('type', 'text')
            if item_type == 'text':
                content.append({'type': 'text', 'text': item.get('text', '')})
            elif item_type in ('image', 'image_url'):
                content.append(self._coerce_image_message(item))
            elif item_type == 'multi_images':
                content.append(self._coerce_multi_images_message(item))
            elif item_type == 'video':
                sample_fps = item.get('sample_fps', self.default_sample_fps)
                content.append(self._coerce_video_message(item, sample_fps=sample_fps))
            elif item_type == 'video_audio':
                content.append(self._coerce_video_audio_message(item))
            elif item_type == 'audio':
                content.append(self._coerce_audio_message(item))
            else:
                raise NotImplementedError('Unsupported content item type: {}'.format(item_type))
        return content

    def _prepare_messages(self, normalized_messages, fallback_audio_lengths=None):
        fallback_audio_lengths = list(self._normalize_audio_lengths(fallback_audio_lengths))
        audio_cursor = 0
        conversations_format = []
        render_plan = []
        for conv in copy.deepcopy(normalized_messages):
            content_format = []
            conv_plan = {'image_count': 0, 'video_count': 0, 'video_entries': [], 'audio_entries': [], 'modal_entries': []}
            for item in conv['content']:
                item_type = item.get('type', 'text')
                if item_type == 'text':
                    content_format.append({'type': 'text', 'text': item.get('text', '')})
                elif item_type in ('image', 'image_url'):
                    content_format.append(self._coerce_image_message(item))
                    conv_plan['image_count'] += 1
                elif item_type == 'multi_images':
                    image_items = self._expand_multi_images(item)
                    for image_item in image_items:
                        content_format.append(self._coerce_image_message(image_item))
                        conv_plan['image_count'] += 1
                elif item_type == 'video':
                    sample_fps = item.get('sample_fps', self.default_sample_fps)
                    content_format.append(self._coerce_video_message(item, sample_fps=sample_fps))
                    self._register_video_entry(conv_plan, audio_length=item.get('audio_length'), explicit_start_seconds=self._resolve_segment_start_seconds(item.get('start_seconds', item.get('video_start_seconds')), conv_plan['video_count']), frame_timestamps=item.get('frame_timestamps'))
                elif item_type == 'video_audio':
                    audio_length, audio_cursor = self._resolve_audio_length_from_item(item, fallback_audio_lengths, audio_cursor, context='structured video_audio content')
                    content_format.append(self._coerce_video_audio_message(item))
                    self._register_video_entry(conv_plan, audio_length=audio_length, explicit_start_seconds=self._resolve_segment_start_seconds(item.get('start_seconds', item.get('video_start_seconds')), conv_plan['video_count']), kind='video_audio', frame_timestamps=item.get('frame_timestamps'))
                elif item_type == 'audio':
                    audio_length, audio_cursor = self._resolve_audio_length_from_item(item, fallback_audio_lengths, audio_cursor, context='structured audio content')
                    content_format.append({'type': 'text', 'text': self._build_audio_placeholder_text()})
                    self._register_audio_entry(conv_plan, audio_length=audio_length, sample_fps=self._resolve_audio_sample_fps(item), explicit_start_seconds=self._resolve_segment_start_seconds(item.get('start_seconds', item.get('audio_start_seconds')), len(conv_plan['audio_entries'])), actual_duration_seconds=self._resolve_audio_actual_duration_seconds(item))
                else:
                    raise NotImplementedError('Unsupported content item type: {}'.format(item_type))
            formatted_message = {'role': conv['role'], 'content': content_format}
            formatted_message.update(self._extract_message_level_extras(conv))
            conversations_format.append(formatted_message)
            render_plan.append(conv_plan)
        return (conversations_format, render_plan)

    def _process_vision_inputs(self, messages):
        media_infos = extract_omni_vision_info(messages)
        if not media_infos:
            return (None, None, None, {})
        images, videos, video_kwargs = process_omni_vision_info(messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        if videos is not None:
            videos, video_metadatas = zip(*videos)
            videos, video_metadatas = (list(videos), list(video_metadatas))
        else:
            video_metadatas = None
        return (images, videos, video_metadatas, video_kwargs)

    def _collect_audio_segment_specs(self, normalized_messages):
        audio_specs = []
        for conv in normalized_messages:
            for item in conv['content']:
                item_type = item.get('type', 'text')
                if item_type == 'video_audio':
                    audio_specs.append({'source': item.get('audio'), 'declared_length': item.get('audio_length'), 'context': 'structured `video_audio` content'})
                elif item_type == 'audio':
                    audio_specs.append({'source': item.get('audio'), 'declared_length': item.get('audio_length'), 'context': 'structured `audio` content'})
        return audio_specs

    def _extract_audio_features_from_sources(self, audio_sources):
        audio_processor = self._get_audio_signal_processor()
        if audio_processor is None:
            raise ValueError('Internal audio processor is disabled.')
        return audio_processor.extract_audio_features(audio_sources)

    def _get_audio_signal_processor(self):
        if not self.enable_internal_audio_processor:
            return None
        if self._audio_signal_processor is not None:
            return self._audio_signal_processor
        from .audio_features import WhisperFeatureExtract
        if self.audio_processor_name_or_path is not None:
            self._audio_signal_processor = WhisperFeatureExtract.from_pretrained(self.audio_processor_name_or_path, whisper_configs=self.audio_processor_kwargs, sampling_rate=self.audio_sampling_rate, chunk_length=self.audio_chunk_length, second_per_window=self.second_per_window)
            return self._audio_signal_processor
        whisper_configs = dict(self.audio_processor_kwargs)
        whisper_configs.setdefault('sampling_rate', self.audio_sampling_rate)
        whisper_configs.setdefault('chunk_length', self.audio_chunk_length)
        whisper_configs.setdefault('feature_size', whisper_configs.get('num_mel_bins', 80))
        whisper_configs.setdefault('hop_length', 160)
        self._audio_signal_processor = WhisperFeatureExtract(whisper_configs=whisper_configs, sampling_rate=self.audio_sampling_rate, chunk_length=self.audio_chunk_length, second_per_window=self.second_per_window)
        return self._audio_signal_processor

    def _maybe_build_audio_inputs(self, normalized_messages, audio_feature, audio_lengths, require_audio_feature):
        normalized_audio_lengths = self._normalize_audio_lengths(audio_lengths)
        audio_specs = self._collect_audio_segment_specs(normalized_messages)
        if not audio_specs:
            return (audio_feature, normalized_audio_lengths)
        missing_length_count = sum((1 for spec in audio_specs if spec.get('declared_length') is None))
        need_fallback_lengths = missing_length_count > len(normalized_audio_lengths)
        need_audio_feature = require_audio_feature and audio_feature is None
        if not need_audio_feature and (not need_fallback_lengths):
            return (audio_feature, normalized_audio_lengths)
        if not self.enable_internal_audio_processor:
            raise ValueError('Internal audio processor is disabled. Please provide `audio_feature` explicitly and set item-level `audio_length` or pass fallback `audio_lengths`.')
        missing_specs = [spec['context'] for spec in audio_specs if spec.get('source') is None]
        if missing_specs:
            raise ValueError('Raw audio signal is required to derive internal audio features/lengths for: {}'.format(', '.join(missing_specs)))
        computed_audio_feature, computed_audio_lengths = self._extract_audio_features_from_sources([spec['source'] for spec in audio_specs])
        for spec, computed_length in zip(audio_specs, computed_audio_lengths):
            declared_length = spec.get('declared_length')
            if declared_length is not None and int(declared_length) != int(computed_length):
                raise ValueError('Explicit `audio_length` for {} does not match raw-audio-derived token length: {} vs {}'.format(spec['context'], int(declared_length), int(computed_length)))
        if need_audio_feature and audio_feature is None:
            audio_feature = computed_audio_feature
        if need_fallback_lengths:
            normalized_audio_lengths = [int(computed_length) for spec, computed_length in zip(audio_specs, computed_audio_lengths) if spec.get('declared_length') is None]
        return (audio_feature, normalized_audio_lengths)

    def _finalize_decoded_text(self, decoded_text, conv_plan, conv_outputs, video_metadatas, running_video_time, continuous_video_timestamps, continuous_audio_timestamps, enable_video_timestamps, enable_audio_timestamps, timestamp_format=None):
        modal_entries = conv_plan.get('modal_entries') or self._legacy_modal_entries(conv_plan)
        if not modal_entries:
            return (decoded_text, running_video_time)
        video_grid_thw = conv_outputs.get('video_grid_thw')
        merge_size = getattr(self.processor.image_processor, 'merge_size', 2)
        temporal_patch_size = getattr(self.processor.video_processor, 'temporal_patch_size', 2)
        local_video_idx = 0
        running_media_time = float(running_video_time)
        for modal_entry in modal_entries:
            if modal_entry.get('kind') in ('video', 'video_audio'):
                if video_grid_thw is None:
                    raise ValueError('Missing `video_grid_thw` for video content in messages.')
                metadata = video_metadatas[local_video_idx] if video_metadatas is not None else {}
                decoded_text, running_media_time = self._finalize_video_entry(decoded_text=decoded_text, video_entry=modal_entry, grid_thw_video=video_grid_thw[local_video_idx], metadata=metadata, merge_size=merge_size, temporal_patch_size=temporal_patch_size, running_media_time=running_media_time, continuous_video_timestamps=continuous_video_timestamps, enable_video_timestamps=enable_video_timestamps, timestamp_format=timestamp_format)
                local_video_idx += 1
            elif modal_entry.get('kind') == 'audio':
                decoded_text, running_media_time = self._finalize_audio_entry(decoded_text=decoded_text, audio_entry=modal_entry, running_media_time=running_media_time, continuous_audio_timestamps=continuous_audio_timestamps, enable_audio_timestamps=enable_audio_timestamps, timestamp_format=timestamp_format)
        return (decoded_text, running_media_time)

    @staticmethod
    def _legacy_modal_entries(conv_plan):
        modal_entries = []
        for video_entry in conv_plan.get('video_entries', []):
            entry = dict(video_entry)
            entry['kind'] = 'video'
            modal_entries.append(entry)
        return modal_entries

    def _register_video_entry(self, conv_plan, audio_length=None, explicit_start_seconds=None, kind='video', frame_timestamps=None):
        video_entry = {'kind': kind, 'audio_length': None if audio_length is None else int(audio_length), 'explicit_start_seconds': explicit_start_seconds, 'frame_timestamps': frame_timestamps}
        conv_plan['video_count'] += 1
        conv_plan['video_entries'].append(video_entry)
        conv_plan['modal_entries'].append(video_entry)
        return video_entry

    def _register_audio_entry(self, conv_plan, audio_length, sample_fps, explicit_start_seconds=None, actual_duration_seconds=None):
        audio_entry = {'kind': 'audio', 'audio_length': int(audio_length), 'sample_fps': float(sample_fps), 'explicit_start_seconds': explicit_start_seconds, 'actual_duration_seconds': None if actual_duration_seconds is None else float(actual_duration_seconds)}
        conv_plan['audio_entries'].append(audio_entry)
        conv_plan['modal_entries'].append(audio_entry)
        return audio_entry

    @staticmethod
    def _extract_audio_sample_count_and_rate(audio_source):
        sampling_rate = None
        data = audio_source
        if isinstance(audio_source, Mapping):
            sampling_rate = audio_source.get('sampling_rate')
            for key in ('audio', 'array', 'samples', 'data'):
                if key in audio_source:
                    data = audio_source[key]
                    break
            else:
                return (None, None)
        if sampling_rate is None:
            return (None, None)
        try:
            sampling_rate = float(sampling_rate)
        except (TypeError, ValueError):
            return (None, None)
        if sampling_rate <= 0:
            return (None, None)
        if isinstance(data, torch.Tensor):
            shape = tuple(data.shape)
        elif isinstance(data, np.ndarray):
            shape = data.shape
        elif isinstance(data, Sequence) and (not isinstance(data, (str, bytes, bytearray))):
            return (len(data), sampling_rate)
        else:
            return (None, None)
        if len(shape) == 0:
            return (1, sampling_rate)
        if len(shape) == 1:
            return (int(shape[0]), sampling_rate)
        if 1 in shape:
            sample_count = 1
            for dim in shape:
                if dim != 1:
                    sample_count *= int(dim)
            return (int(sample_count), sampling_rate)
        return (int(shape[0]), sampling_rate)

    def _resolve_audio_actual_duration_seconds(self, item):
        for key in ('audio_duration_seconds', 'duration_seconds'):
            value = item.get(key)
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        sample_count, sampling_rate = self._extract_audio_sample_count_and_rate(item.get('audio'))
        if sample_count is None or sampling_rate is None:
            return None
        return float(sample_count) / float(sampling_rate)

    def _resolve_audio_length_from_item(self, item, audio_lengths, audio_cursor, context):
        audio_length = item.get('audio_length')
        if audio_length is None:
            if audio_cursor >= len(audio_lengths):
                raise ValueError('Missing `audio_length` for {}. Provide item-level `audio_length` or pass fallback `audio_lengths`.'.format(context))
            audio_length = audio_lengths[audio_cursor]
            audio_cursor += 1
        return (int(audio_length), audio_cursor)

    def _resolve_audio_sample_fps(self, item):
        audio_sample_fps = item.get('audio_sample_fps')
        if audio_sample_fps is not None:
            return float(audio_sample_fps)
        sample_fps = item.get('sample_fps')
        if sample_fps is not None:
            return float(sample_fps)
        return float(self.default_audio_sample_fps)

    def _resolve_segment_start_seconds(self, start_seconds, segment_idx):
        if start_seconds is None:
            return None
        if isinstance(start_seconds, Sequence) and (not isinstance(start_seconds, (str, bytes))):
            return float(start_seconds[segment_idx])
        return float(start_seconds)

    def _normalize_media_dict(self, value, expected_type, default_key):
        if isinstance(value, dict):
            info = dict(value)
        else:
            info = {default_key: value}
        info['type'] = expected_type
        if expected_type in ('image', 'image_url') and 'url' in info and ('image' not in info) and ('image_url' not in info):
            info['image_url'] = info.pop('url')
        if expected_type == 'video' and 'url' in info and ('video' not in info):
            info['video'] = info.pop('url')
        return info

    def _coerce_image_message(self, image):
        info = self._normalize_media_dict(image, 'image', 'image')
        if self.total_pixels is not None:
            info.setdefault('total_pixels', self.total_pixels)
        if self.min_pixels is not None:
            info.setdefault('min_pixels', self.min_pixels)
        if self.max_pixels is not None:
            info.setdefault('max_pixels', self.max_pixels)
        return info

    def _coerce_multi_images_message(self, item):
        info = dict(item)
        info['type'] = 'multi_images'
        images = info.get('images', info.get('multi_images'))
        if images is None:
            raise ValueError('`multi_images` item must contain `images` or `multi_images`.')
        return info

    def _expand_multi_images(self, item):
        images = item.get('images', item.get('multi_images'))
        if not isinstance(images, Sequence) or isinstance(images, (str, bytes, bytearray)):
            raise TypeError('`multi_images` item must contain an image sequence.')
        return [{'type': 'image', 'image': image, **{k: v for k, v in item.items() if k not in {'type', 'images', 'multi_images'}}} for image in images]

    def _coerce_video_message(self, video, sample_fps):
        info = self._normalize_media_dict(video, 'video', 'video')
        if self.total_pixels is not None:
            info.setdefault('total_pixels', self.total_pixels)
        if self.min_pixels is not None:
            info.setdefault('min_pixels', self.min_pixels)
        if self.max_pixels is not None:
            info.setdefault('max_pixels', self.max_pixels)
        info.setdefault('sample_fps', float(sample_fps))
        if isinstance(info.get('video'), str) and 'fps' not in info and ('sample_fps' in info):
            info['fps'] = float(info['sample_fps'])
        return info

    def _coerce_video_audio_message(self, item):
        sample_fps = item.get('sample_fps', self.default_sample_fps)
        info = self._coerce_video_message(item, sample_fps=sample_fps)
        info['type'] = 'video_audio'
        if 'audio' in item:
            info['audio'] = item['audio']
        if item.get('audio_length') is not None:
            info['audio_length'] = int(item.get('audio_length'))
        if item.get('audio_sample_fps') is not None:
            info['audio_sample_fps'] = float(item.get('audio_sample_fps'))
        if item.get('audio_start_seconds') is not None:
            info['audio_start_seconds'] = item.get('audio_start_seconds')
        if item.get('video_start_seconds') is not None:
            info['video_start_seconds'] = item.get('video_start_seconds')
        if item.get('start_seconds') is not None:
            info['start_seconds'] = item.get('start_seconds')
        return info

    def _coerce_audio_message(self, item):
        info = dict(item)
        info['type'] = 'audio'
        if info.get('audio_length') is not None:
            info['audio_length'] = int(info['audio_length'])
        if info.get('sample_fps') is not None:
            info['sample_fps'] = float(info['sample_fps'])
        if info.get('audio_sample_fps') is not None:
            info['audio_sample_fps'] = float(info['audio_sample_fps'])
        return info

    def _build_video_placeholder_text(self, block_repeat=1, include_audio_pad=False):
        placeholder = '<|vision_start|>' + '<|video_pad|>' * int(block_repeat)
        if include_audio_pad:
            placeholder += '<|audio_pad|>'
        placeholder += '<|vision_end|>'
        return placeholder

    def _build_audio_placeholder_text(self):
        return '<|audio_start|><|audio_pad|><|audio_end|>'

    @staticmethod
    def _prepare_messages_for_processor_chat_template(messages):
        prepared_messages = []
        for message in copy.deepcopy(messages):
            content = []
            for item in message.get('content', []):
                if isinstance(item, Mapping) and item.get('type') == 'video_audio':
                    downgraded = dict(item)
                    downgraded['type'] = 'video'
                    content.append(downgraded)
                else:
                    content.append(item)
            message['content'] = content
            prepared_messages.append(message)
        return prepared_messages

    def _restore_video_audio_chat_placeholders(self, rendered_text, render_plan):
        if not isinstance(rendered_text, str):
            return rendered_text
        video_modal_kinds = []
        for conv_plan in render_plan:
            for modal_entry in conv_plan.get('modal_entries', []):
                kind = modal_entry.get('kind')
                if kind in ('video', 'video_audio'):
                    video_modal_kinds.append(kind)
        if not video_modal_kinds or 'video_audio' not in video_modal_kinds:
            return rendered_text
        raw_video_placeholder = self._build_video_placeholder_text(include_audio_pad=False)
        video_audio_placeholder = self._build_video_placeholder_text(include_audio_pad=True)
        parts = []
        cursor = 0
        for kind in video_modal_kinds:
            placeholder_idx = rendered_text.find(raw_video_placeholder, cursor)
            if placeholder_idx < 0:
                raise ValueError('Video placeholder block is missing from chat template output.')
            parts.append(rendered_text[cursor:placeholder_idx])
            parts.append(video_audio_placeholder if kind == 'video_audio' else raw_video_placeholder)
            cursor = placeholder_idx + len(raw_video_placeholder)
        parts.append(rendered_text[cursor:])
        return ''.join(parts)

    def _build_raw_timestamp_token(self, seconds_value):
        timestamp_text = self.timestamp_format.format(float(seconds_value)).strip()
        return f'<{timestamp_text}>'

    def _replace_first_media_placeholder(self, decoded_text, origin_string, replacement, leading_token=None):
        search_targets = []
        if leading_token:
            search_targets.append(str(leading_token) + str(origin_string))
        search_targets.append(str(origin_string))
        for search_target in search_targets:
            placeholder_idx = decoded_text.find(search_target)
            if placeholder_idx >= 0:
                return decoded_text[:placeholder_idx] + replacement + decoded_text[placeholder_idx + len(search_target):]
        raise ValueError('Media placeholder block is missing from decoded text.')

    @staticmethod
    def _get_metadata_value(metadata, key, default=None):
        if metadata is None:
            return default
        if isinstance(metadata, dict):
            return metadata.get(key, default)
        return getattr(metadata, key, default)

    def _calculate_qwen3_video_timestamps(self, indices, video_fps, merge_size=2):
        if indices is None:
            return []
        if not isinstance(indices, list):
            indices = list(indices)
        if len(indices) == 0:
            return []
        if len(indices) % merge_size != 0:
            indices.extend((indices[-1] for _ in range(merge_size - len(indices) % merge_size)))
        timestamps = [float(idx) / float(video_fps) for idx in indices]
        return [(timestamps[i] + timestamps[i + merge_size - 1]) / 2.0 for i in range(0, len(timestamps), merge_size)]

    def _compute_video_segment_duration(self, metadata, fps):
        total_num_frames = self._get_metadata_value(metadata, 'total_num_frames')
        if total_num_frames is not None and fps > 0:
            return float(total_num_frames) / float(fps)
        frames_indices = self._get_metadata_value(metadata, 'frames_indices')
        if frames_indices:
            return (float(max(frames_indices)) + 1.0) / float(fps)
        return 0.0

    @staticmethod
    def _resolve_entry_start_seconds(explicit_start_seconds, running_media_time, enable_continuous):
        if explicit_start_seconds is not None:
            return float(explicit_start_seconds)
        if enable_continuous:
            return float(running_media_time)
        return 0.0

    def _split_audio_length_for_video(self, audio_length, grid_t, fps, temporal_patch_size):
        if audio_length is None:
            return [0] * int(grid_t)
        if fps > 0:
            second_per_grid_t = float(temporal_patch_size) / float(fps)
            audio_tokens_per_grid_t = second_per_grid_t / float(self.second_per_window)
            return split_into_groups_3vl([int(audio_length)], [int(grid_t)], [audio_tokens_per_grid_t])[0]
        return split_into_groups_3vl([int(audio_length)], [int(grid_t)])[0]

    def _resolve_effective_audio_length(self, audio_length, actual_duration_seconds=None):
        audio_length = int(audio_length)
        if audio_length <= 0:
            return 0
        if actual_duration_seconds is None:
            return audio_length
        try:
            actual_duration_seconds = float(actual_duration_seconds)
        except (TypeError, ValueError):
            return audio_length
        if actual_duration_seconds <= 0:
            return audio_length
        effective_audio_length = int(math.ceil(actual_duration_seconds / float(self.second_per_window) - 1e-09))
        return max(1, min(audio_length, effective_audio_length))

    def _build_audio_segment_groups(self, audio_length, sample_fps, base_start_seconds, actual_duration_seconds=None):
        audio_length = int(audio_length)
        if audio_length <= 0:
            return ([], [], 0.0, 0)
        if sample_fps <= 0:
            raise ValueError('`sample_fps` for audio must be positive, got {}'.format(sample_fps))
        padded_duration_seconds = float(audio_length) * float(self.second_per_window)
        effective_audio_length = self._resolve_effective_audio_length(audio_length, actual_duration_seconds)
        if actual_duration_seconds is None:
            duration_seconds = padded_duration_seconds
        else:
            try:
                duration_seconds = float(actual_duration_seconds)
            except (TypeError, ValueError):
                duration_seconds = padded_duration_seconds
            duration_seconds = min(padded_duration_seconds, max(0.0, duration_seconds))
            if duration_seconds <= 0:
                duration_seconds = min(padded_duration_seconds, float(effective_audio_length) * float(self.second_per_window))
        group_count = max(1, int(math.ceil(duration_seconds * float(sample_fps) - 1e-09)))
        tokens_per_group = 1.0 / (float(sample_fps) * float(self.second_per_window))
        audio_groups, timestamps, token_offset = [], [], 0
        for group_index in range(group_count):
            end = min(effective_audio_length, int(math.ceil((group_index + 1) * tokens_per_group - 1e-9)))
            if end > token_offset:
                timestamps.append(float(base_start_seconds) + token_offset * float(self.second_per_window))
                audio_groups.append(end - token_offset)
                token_offset = end
        padding_audio_length = max(0, audio_length - effective_audio_length)
        if padding_audio_length > 0 and audio_groups:
            audio_groups[-1] += int(padding_audio_length)
        return (audio_groups, timestamps, duration_seconds, effective_audio_length)

    def _finalize_video_entry(self, decoded_text, video_entry, grid_thw_video, metadata, merge_size, temporal_patch_size, running_media_time, continuous_video_timestamps, enable_video_timestamps, timestamp_format=None):
        grid_t = int(grid_thw_video[0])
        block_repeat = int(grid_thw_video[1] * grid_thw_video[2] // merge_size ** 2)
        origin_string = self._build_video_placeholder_text(block_repeat=block_repeat, include_audio_pad=False)
        if decoded_text.count(origin_string) < grid_t:
            raise ValueError('Video placeholder count is insufficient for grid {} with kind {}.'.format(tuple((int(x) for x in grid_thw_video.tolist())), video_entry.get('kind', 'video')))
        fps = self._get_metadata_value(metadata, 'fps', self.default_sample_fps)
        fps = float(self.default_sample_fps if fps in (None, 0) else fps)
        frames_indices = self._get_metadata_value(metadata, 'frames_indices')
        if frames_indices is None:
            frames_indices = list(range(grid_t * int(temporal_patch_size)))
        timestamps = self._calculate_qwen3_video_timestamps(frames_indices, fps, temporal_patch_size)
        if len(timestamps) < grid_t and timestamps:
            timestamps.extend([timestamps[-1]] * (grid_t - len(timestamps)))
        elif not timestamps:
            timestamps = [0.0] * grid_t
        timestamps = timestamps[:grid_t]
        template_timestamps = timestamps
        frame_times = video_entry.get('frame_timestamps')
        if frame_times is not None:
            if len(frame_times) not in (grid_t * int(temporal_patch_size), grid_t * int(temporal_patch_size) - 1):
                raise ValueError('Decoded frame timestamps do not match the visual grid')
            timestamps = self._calculate_qwen3_video_timestamps(frame_times, 1.0, temporal_patch_size)
        video_start_seconds = self._resolve_entry_start_seconds(video_entry.get('explicit_start_seconds'), running_media_time, continuous_video_timestamps)
        per_timestep_audio_len = self._split_audio_length_for_video(video_entry.get('audio_length'), grid_t, fps, temporal_patch_size)
        resolved_timestamps = [video_start_seconds + float(timestamp_value) for timestamp_value in timestamps]
        resolved_audio_groups = [int(audio_len) for audio_len in per_timestep_audio_len]
        video_entry['resolved_video_timestamps'] = resolved_timestamps
        video_entry['resolved_audio_groups'] = resolved_audio_groups
        video_entry['resolved_video_block_repeat'] = block_repeat
        for base_timestamp_value, timestamp_value, audio_len in zip(template_timestamps, resolved_timestamps, resolved_audio_groups):
            timestamp_token = self._format_timestamp(timestamp_value, modality='video', enable_video_timestamps=enable_video_timestamps, timestamp_format=timestamp_format)
            replacement = self._build_video_placeholder_text(block_repeat=block_repeat, include_audio_pad=False)
            if audio_len > 0:
                replacement = replacement.replace('<|vision_end|>', '<|audio_pad|>' * int(audio_len) + '<|vision_end|>', 1)
            decoded_text = self._replace_first_media_placeholder(decoded_text, origin_string=origin_string, replacement=timestamp_token + replacement, leading_token=self._build_raw_timestamp_token(base_timestamp_value))
        segment_duration = self._compute_video_segment_duration(metadata, fps)
        video_entry['resolved_segment_duration_seconds'] = float(segment_duration)
        running_media_time = max(running_media_time, video_start_seconds + segment_duration)
        return (decoded_text, running_media_time)

    def _finalize_audio_entry(self, decoded_text, audio_entry, running_media_time, continuous_audio_timestamps, enable_audio_timestamps, timestamp_format=None):
        origin_string = self._build_audio_placeholder_text()
        if origin_string not in decoded_text:
            raise ValueError('Audio placeholder block is missing for standalone audio content.')
        audio_start_seconds = self._resolve_entry_start_seconds(audio_entry.get('explicit_start_seconds'), running_media_time, continuous_audio_timestamps)
        audio_groups, timestamps, duration_seconds, effective_audio_length = self._build_audio_segment_groups(audio_entry['audio_length'], float(audio_entry.get('sample_fps', self.default_audio_sample_fps)), audio_start_seconds, actual_duration_seconds=audio_entry.get('actual_duration_seconds'))
        resolved_audio_groups = [int(audio_len) for audio_len in audio_groups]
        resolved_timestamps = [float(timestamp_value) for timestamp_value in timestamps]
        audio_entry['resolved_audio_timestamps'] = resolved_timestamps
        audio_entry['resolved_audio_groups'] = resolved_audio_groups
        audio_entry['resolved_effective_audio_length'] = int(effective_audio_length)
        audio_entry['resolved_padding_audio_length'] = int(audio_entry['audio_length']) - int(effective_audio_length)
        audio_entry['resolved_segment_duration_seconds'] = float(duration_seconds)
        replacement = '<|audio_start|>'
        for timestamp_value, audio_len in zip(resolved_timestamps, resolved_audio_groups):
            replacement += self._format_timestamp(timestamp_value, modality='audio', enable_audio_timestamps=enable_audio_timestamps, timestamp_format=timestamp_format)
            replacement += '<|audio_pad|>' * int(audio_len)
        replacement += '<|audio_end|>'
        decoded_text = decoded_text.replace(origin_string, replacement, 1)
        running_media_time = max(running_media_time, audio_start_seconds + duration_seconds)
        return (decoded_text, running_media_time)

    def _collect_audio_lengths(self, render_plan):
        audio_lengths = []
        for conv_plan in render_plan:
            for modal_entry in conv_plan.get('modal_entries', []):
                if modal_entry.get('audio_length') is not None:
                    audio_lengths.append(int(modal_entry['audio_length']))
        return audio_lengths

    def _validate_final_modal_tokens(self, outputs, input_id, audio_feature, audio_lengths):
        decoded_text = self._get_tokenizer().decode(input_id, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if outputs.get('video_grid_thw') is not None:
            video_pad_num = decoded_text.count('<|video_pad|>')
            video_grid_num = (outputs['video_grid_thw'].prod(dim=1) // 4).sum().item()
            assert video_grid_num == video_pad_num, 'video_grid_num vs video_pad_num {} vs {}'.format(video_grid_num, video_pad_num)
        if outputs.get('image_grid_thw') is not None:
            image_pad_num = decoded_text.count('<|image_pad|>')
            image_grid_num = (outputs['image_grid_thw'].prod(dim=1) // 4).sum().item()
            assert image_grid_num == image_pad_num, 'image_grid_num vs image_pad_num, {} vs {}'.format(image_grid_num, image_pad_num)
        audio_token_number = decoded_text.count('<|audio_pad|>')
        if audio_lengths:
            assert audio_token_number == sum(audio_lengths), (audio_token_number, audio_lengths)
        if audio_token_number > 0 and audio_feature is not None:
            expected_ratio = int(round(float(audio_feature.size(2)) * float(self.second_per_window) / float(self.audio_chunk_length)))
            actual_ratio = int(audio_feature.size(0) * audio_feature.size(2)) // int(audio_token_number)
            assert actual_ratio == expected_ratio, (audio_feature.size(), audio_token_number, actual_ratio, expected_ratio, self.second_per_window)

    def _processor_apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        processor_messages = self._prepare_messages_for_processor_chat_template(messages)
        if self.enable_thinking is not None and 'enable_thinking' not in kwargs:
            kwargs = dict(kwargs)
            kwargs['enable_thinking'] = self.enable_thinking
        try:
            return self.processor.apply_chat_template(processor_messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)
        except TypeError:
            if 'enable_thinking' in kwargs:
                kwargs = dict(kwargs)
                kwargs.pop('enable_thinking', None)
                return self.processor.apply_chat_template(processor_messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)
            raise

    def _render_message_fragment(self, conv):
        try:
            return self._processor_apply_chat_template([conv], tokenize=False, add_generation_prompt=False)
        except Exception as exc:
            if 'No user query found in messages' not in str(exc):
                raise
        role = conv.get('role')
        user_stub = {'role': 'user', 'content': [{'type': 'text', 'text': ' '}]}
        if role == 'assistant':
            prefix = self._processor_apply_chat_template([user_stub], tokenize=False, add_generation_prompt=False)
            rendered = self._processor_apply_chat_template([user_stub, conv], tokenize=False, add_generation_prompt=False)
            if not rendered.startswith(prefix):
                raise ValueError('Failed to isolate assistant message fragment from chat template output.')
            return rendered[len(prefix):]
        if role == 'system':
            suffix = self._processor_apply_chat_template([user_stub], tokenize=False, add_generation_prompt=False)
            rendered = self._processor_apply_chat_template([conv, user_stub], tokenize=False, add_generation_prompt=False)
            if not rendered.endswith(suffix):
                raise ValueError('Failed to isolate system message fragment from chat template output.')
            return rendered[:-len(suffix)] if suffix else rendered
        raise

    def _get_tokenizer(self):
        return getattr(self.processor, 'tokenizer', self.tokenizer)

    def _normalize_role(self, role):
        roles_mapping = {'human': 'user', 'gpt': 'assistant'}
        return roles_mapping.get(role, role)

    def _format_timestamp(self, seconds_value, modality='video', enable_video_timestamps=None, enable_audio_timestamps=None, timestamp_format=None):
        if modality == 'audio':
            enabled = self.enable_audio_timestamps if enable_audio_timestamps is None else enable_audio_timestamps
            if not enabled:
                return ''
        else:
            enabled = self.enable_video_timestamps if enable_video_timestamps is None else enable_video_timestamps
            if not enabled:
                return ''
        resolved_timestamp_format = self.timestamp_format if timestamp_format is None else timestamp_format
        timestamp_text = resolved_timestamp_format.format(float(seconds_value)).strip()
        return f'<{timestamp_text}>'

    @staticmethod
    def _slice_media(values, start, count):
        if values is None or count <= 0:
            return None
        sliced = values[start:start + count]
        if len(sliced) == 0:
            return None
        return sliced

    @staticmethod
    def _normalize_audio_lengths(audio_lengths):
        if audio_lengths is None:
            return []
        if isinstance(audio_lengths, torch.Tensor):
            audio_lengths = audio_lengths.tolist()
        if not isinstance(audio_lengths, Sequence) or isinstance(audio_lengths, (str, bytes)):
            return [int(audio_lengths)]
        return [int(x) for x in audio_lengths]

class Qwen3VLOmniConversationsProcessor(object):

    def __init__(self, pretrained_model_name_or_path, input_text_key='conversations', input_media_key='media_list', input_audio_feature_key='audio_feature', audio_lengths_key='audio_lengths', output_messages_key=None, build_labels=False, return_position_ids=True, skip_gpt_content=False, max_text_length=None, max_num_images=None, **kwargs):
        self.input_text_key = input_text_key
        self.input_media_key = input_media_key
        self.input_audio_feature_key = input_audio_feature_key
        self.audio_lengths_key = audio_lengths_key
        self.output_messages_key = output_messages_key
        self.build_labels = build_labels
        self.return_position_ids = return_position_ids
        self.skip_gpt_content = skip_gpt_content
        self.max_text_length = max_text_length
        self.max_num_images = max_num_images
        processor_cache_key = (pretrained_model_name_or_path, _freeze_cache_value(kwargs))
        if processor_cache_key not in _OMNI_PROCESSOR_CACHE:
            _OMNI_PROCESSOR_CACHE[processor_cache_key] = Qwen3VLOmniProcessor(pretrained_model_name_or_path=pretrained_model_name_or_path, **kwargs)
        self.omni_processor = _OMNI_PROCESSOR_CACHE[processor_cache_key]
        self.processor = self.omni_processor.processor
        self.tokenizer = self.omni_processor.tokenizer

    @staticmethod
    def _extract_runtime_timestamp_kwargs(results):
        if not isinstance(results, Mapping):
            return {}
        runtime_kwargs = {}
        for key in ('enable_video_timestamps', 'enable_audio_timestamps', 'continuous_media_timestamps', 'continuous_video_timestamps', 'continuous_audio_timestamps'):
            if key in results:
                runtime_kwargs[key] = results.get(key)
        return runtime_kwargs

    def __call__(self, results):
        runtime_kwargs = self._extract_runtime_timestamp_kwargs(results)
        messages = self.build_messages(results[self.input_text_key], results.get(self.input_media_key), timestamp_kwargs=runtime_kwargs)
        outputs = self.omni_processor(messages=messages, audio_feature=results.get(self.input_audio_feature_key), audio_lengths=results.get(self.audio_lengths_key), build_labels=self.build_labels, return_position_ids=self.return_position_ids, return_tensors='pt', add_generation_prompt=False, do_resize=False, do_sample_frames=False, **runtime_kwargs)
        if self._uses_standalone_audio_budget(messages, runtime_kwargs):
            audio_id = self.tokenizer.convert_tokens_to_ids('<|audio_pad|>')
            text_count = int((outputs['input_ids'] != audio_id).sum())
            if text_count > int(self.max_text_length):
                raise ValueError(f'Audio text and timestamps exceed the text budget: {text_count}')
        if self.output_messages_key is not None:
            results[self.output_messages_key] = messages
        results.update(outputs)
        return results

    def apply_chat_template(self, conversations=None, results=None, messages=None, **kwargs):
        if messages is None:
            if conversations is None:
                raise ValueError('Either `messages` or `conversations` must be provided.')
            media_list = results.get(self.input_media_key) if results is not None else None
            messages = self.build_messages(conversations, media_list, timestamp_kwargs=self._extract_runtime_timestamp_kwargs(results))
        runtime_kwargs = self._extract_runtime_timestamp_kwargs(results)
        runtime_kwargs.update(kwargs)
        return self.omni_processor.apply_chat_template(messages, **runtime_kwargs)

    def build_messages(self, conversations, media_list, timestamp_kwargs=None):
        media_list = list(media_list or [])
        media_cursor = 0
        processed_image_count = 0
        messages, protected_text = [], []
        for conv in copy.deepcopy(conversations):
            role = conv['role'] if 'role' in conv else conv['from']
            raw_content = conv['content'] if 'content' in conv else conv['value']
            role = self.omni_processor._normalize_role(role)
            if self.skip_gpt_content and role == 'assistant':
                continue
            instruction = conv.pop('_embedding_instruction', None)
            if instruction is None:
                content = self._build_message_content(raw_content, media_list, media_cursor, processed_image_count)
            else:
                content = self._build_instruction_content(raw_content, instruction, media_list, media_cursor, processed_image_count)
            media_cursor = content.pop('media_cursor')
            processed_image_count = content.pop('processed_image_count')
            message = {'role': role, 'content': content['content']}
            message.update(self.omni_processor._extract_message_level_extras(conv))
            messages.append(message)
            if instruction is not None:
                protected_text.append(message['content'][-1 if instruction['move_to_tail'] else 0])
        if media_cursor != len(media_list):
            raise ValueError('Number of consumed media items ({}) does not match `media_list` length ({}).'.format(media_cursor, len(media_list)))
        self._budget_standalone_audio_text(messages, protected_text, timestamp_kwargs)
        return messages

    def _uses_standalone_audio_budget(self, messages, timestamp_kwargs=None):
        _, settings = self.omni_processor._pop_runtime_timestamp_settings(timestamp_kwargs)
        kinds = {item.get('type', 'text') for message in messages for item in message['content']}
        return (self.max_text_length is not None and settings['enable_audio_timestamps']
                and 'audio' in kinds and kinds <= {'text', 'audio'})

    def _budget_standalone_audio_text(self, messages, protected_text, timestamp_kwargs=None):
        if not self._uses_standalone_audio_budget(messages, timestamp_kwargs):
            return
        processor = self.omni_processor
        _, settings = processor._pop_runtime_timestamp_settings(timestamp_kwargs)
        running_time = 0.
        text_items, formatted = [], []
        for message in messages:
            placeholders, audio_index = [], 0
            for item in message['content']:
                if item.get('type', 'text') == 'text':
                    text_items.append(item)
                    placeholders.append(item)
                    continue
                duration = processor._resolve_audio_actual_duration_seconds(item)
                if duration is None and item.get('audio') is not None:
                    samples, rate = processor._extract_audio_sample_count_and_rate({
                        'array': item['audio'],
                        'sampling_rate': item.get('sampling_rate', processor.audio_sampling_rate),
                    })
                    if samples is not None and rate is not None:
                        duration = samples / rate
                        item['audio_duration_seconds'] = duration
                if duration is None and item.get('audio_length') is not None:
                    duration = int(item['audio_length']) * processor.second_per_window
                if duration is None or not math.isfinite(duration) or duration <= 0:
                    raise ValueError('Standalone audio text budgeting requires a valid duration')
                fps = processor._resolve_audio_sample_fps(item)
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError('Standalone audio timestamps require positive finite FPS')
                explicit = processor._resolve_segment_start_seconds(
                    item.get('start_seconds', item.get('audio_start_seconds')), audio_index)
                start = processor._resolve_entry_start_seconds(
                    explicit, running_time, settings['continuous_audio_timestamps'])
                if not math.isfinite(start):
                    raise ValueError('Standalone audio start time must be finite')
                audio_length = item.get('audio_length')
                if audio_length is None:
                    audio_length = max(1, int(math.ceil(duration / processor.second_per_window - 1e-9)))
                _, timestamps, _, _ = processor._build_audio_segment_groups(
                    audio_length, fps, start, duration)
                replacement = '<|audio_start|>'
                for timestamp in timestamps:
                    stamp = processor._format_timestamp(timestamp, modality='audio',
                        enable_audio_timestamps=settings['enable_audio_timestamps'])
                    replacement += stamp + '<|audio_pad|>'
                replacement += '<|audio_end|>'
                running_time = max(running_time, start + duration)
                placeholders.append({'type': 'text', 'text': replacement})
                audio_index += 1
            formatted.append(dict(message, content=placeholders))
        audio_id = self.tokenizer.convert_tokens_to_ids('<|audio_pad|>')

        def excess():
            # One audio pad per group preserves text boundaries without encoding features.
            count = sum(sum(token != audio_id for token in self.tokenizer.encode(
                processor._render_message_fragment(message))) for message in formatted)
            return count - int(self.max_text_length)

        protected_ids = {id(item) for item in protected_text}
        overflow = excess()
        for item in reversed(text_items):
            if overflow <= 0:
                break
            if id(item) in protected_ids:
                continue
            ids = self.tokenizer.encode(item.get('text', ''), add_special_tokens=False)
            while overflow > 0 and item.get('text'):
                ids = ids[:max(0, len(ids)-overflow)]
                item['text'] = self.tokenizer.decode(ids, skip_special_tokens=False)
                overflow = excess()
        if overflow > 0:
            raise ValueError('Audio timestamps and instruction exceed max_text_length')

    def _build_message_content(self, raw_content, media_list, media_cursor, processed_image_count, truncate=True):
        if isinstance(raw_content, str):
            parts = self._split_special_tokens(raw_content)
            strip_text_parts = any((part in self._special_tokens() for part in parts))
            content = []
            for part in parts:
                if part in self._special_tokens():
                    expanded, media_cursor, processed_image_count = self._consume_media(part, media_list, media_cursor, processed_image_count)
                    content.extend(expanded)
                else:
                    text = part.strip() if strip_text_parts else part
                    if text:
                        content.append({'type': 'text', 'text': text})
            return {'content': self._truncate_text_items(content) if truncate else content, 'media_cursor': media_cursor, 'processed_image_count': processed_image_count}
        if not isinstance(raw_content, Sequence) or isinstance(raw_content, (str, bytes, bytearray)):
            raise TypeError('Unsupported conversations content type: {!r}'.format(type(raw_content)))
        content = []
        for item in raw_content:
            if isinstance(item, str):
                parts = self._split_special_tokens(item)
                strip_text_parts = any((part in self._special_tokens() for part in parts))
                for part in parts:
                    if part in self._special_tokens():
                        expanded, media_cursor, processed_image_count = self._consume_media(part, media_list, media_cursor, processed_image_count)
                        content.extend(expanded)
                    else:
                        text = part.strip() if strip_text_parts else part
                        if text:
                            content.append({'type': 'text', 'text': text})
            else:
                content.append(item)
        return {'content': self._truncate_text_items(content) if truncate else content, 'media_cursor': media_cursor, 'processed_image_count': processed_image_count}

    def _consume_media(self, special_token, media_list, media_cursor, processed_image_count):
        is_image = special_token in (self.omni_processor.image_token, self.omni_processor.multi_images_token)
        if is_image and self.max_num_images is not None and (processed_image_count >= self.max_num_images):
            return ([], media_cursor, processed_image_count)
        if media_cursor >= len(media_list):
            return ([], media_cursor, processed_image_count)
        expanded = self._expand_media_spec(special_token, media_list[media_cursor])
        media_cursor += 1
        if is_image:
            if self.max_num_images is not None:
                expanded = expanded[:max(0, self.max_num_images - processed_image_count)]
            processed_image_count += len(expanded)
        return (expanded, media_cursor, processed_image_count)

    def _truncate_text_items(self, content):
        if self.max_text_length is None:
            return content
        remaining = int(self.max_text_length)
        truncated = []
        text_budget_exhausted = remaining <= 0
        for item in content:
            if not isinstance(item, dict) or item.get('type') != 'text':
                truncated.append(item)
                continue
            if text_budget_exhausted:
                continue
            text = item.get('text', '')
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) > remaining:
                text = self.tokenizer.decode(token_ids[:remaining], skip_special_tokens=True)
                token_ids = token_ids[:remaining]
            if text:
                new_item = dict(item)
                new_item['text'] = text
                truncated.append(new_item)
            remaining -= len(token_ids)
            text_budget_exhausted = remaining <= 0
        return truncated

    def _special_tokens(self):
        return (self.omni_processor.video_audio_token, self.omni_processor.multi_images_token, self.omni_processor.video_token, self.omni_processor.image_token, self.omni_processor.audio_token)

    def _split_special_tokens(self, content):
        import re
        pattern = '({})'.format('|'.join((re.escape(token) for token in self._special_tokens())))
        return [part for part in re.split(pattern, content) if part]

    def _expand_media_spec(self, special_token, media_spec):
        if not isinstance(media_spec, dict):
            raise TypeError('Each `media_list` item must be a dict, got {!r}.'.format(type(media_spec)))
        if special_token == self.omni_processor.image_token:
            return [self._build_image_item(media_spec)]
        if special_token == self.omni_processor.multi_images_token:
            return self._build_multi_images_items(media_spec)
        if special_token == self.omni_processor.video_token:
            return [self._build_video_item(media_spec)]
        if special_token == self.omni_processor.video_audio_token:
            return [self._build_video_audio_item(media_spec)]
        if special_token == self.omni_processor.audio_token:
            return [self._build_audio_item(media_spec)]
        raise NotImplementedError('Unsupported special token: {}'.format(special_token))

    def _build_image_item(self, media_spec):
        item = dict(media_spec)
        item.setdefault('type', 'image')
        if item.get('type') not in ('image', 'image_url'):
            raise ValueError('`<image>` expects media type `image`/`image_url`, got {}.'.format(item.get('type')))
        return item

    def _build_multi_images_items(self, media_spec):
        images = media_spec.get('images', media_spec.get('multi_images', media_spec.get('image')))
        if not isinstance(images, Sequence) or isinstance(images, (str, bytes, bytearray)):
            raise ValueError('`<multi_images>` expects `images` or `multi_images` sequence in `media_list`.')
        base = {k: v for k, v in media_spec.items() if k not in {'type', 'images', 'multi_images', 'image'}}
        return [{'type': 'image', 'image': image, **base} for image in images]

    def _build_video_item(self, media_spec):
        item = dict(media_spec)
        item['type'] = 'video'
        if 'video' not in item:
            raise ValueError('`<video>` expects `video` in corresponding `media_list` item.')
        return item

    def _build_video_audio_item(self, media_spec):
        item = dict(media_spec)
        item['type'] = 'video_audio'
        if 'video' not in item:
            raise ValueError('`<video_audio>` expects `video` in corresponding `media_list` item.')
        return item

    def _build_audio_item(self, media_spec):
        item = dict(media_spec)
        item['type'] = 'audio'
        if 'audio' not in item and item.get('audio_length') is None:
            raise ValueError('`<audio>` expects raw `audio` or explicit `audio_length` in corresponding `media_list` item.')
        return item

    def _build_instruction_content(self, raw_content, instruction, media_list, media_cursor, processed_image_count):
        prefix = instruction['prefix']
        if not isinstance(raw_content, str) or not raw_content.startswith(prefix):
            raise ValueError('Injected instruction was changed before omni preprocessing')
        prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        if self.max_text_length is not None and len(prefix_tokens) > self.max_text_length:
            raise ValueError('Injected instruction exceeds max_text_length')
        content = self._build_message_content(raw_content[len(prefix):], media_list, media_cursor, processed_image_count, truncate=False)
        items = self._truncate_text_items([{'type': 'text', 'text': prefix}] + content['content'])
        if instruction['move_to_tail']:
            items = items[1:] + [{'type': 'text', 'text': '\n' + prefix[:-1]}]
        content['content'] = items
        return content
