#pragma once

#include "native_audio_features.h"
#include <cmath>
#include <cstdlib>
#include <optional>
#include <regex>

namespace wemm_embedding {

using json = nlohmann::ordered_json;

struct av_window {
    double video_origin;
    double video_end;
    double audio_start;
    double audio_end;
    bool muxed;
    json video_stream;
};

inline std::optional<double> seconds(const json & row, const char * key) {
    const auto pos = row.find(key);
    if (pos == row.end() || !pos->is_string()) return std::nullopt;
    const auto & text = pos->get_ref<const std::string &>();
    char * end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end || !std::isfinite(value)) return std::nullopt;
    return value;
}

inline const json & single_track(const json & info, const std::string & type) {
    const json * match = nullptr;
    for (const auto & stream : info.at("streams")) {
        if (stream.value("codec_type", "") != type) continue;
        wemm_audio::need(!match, "expected one " + type + " track for joint AV");
        match = &stream;
    }
    wemm_audio::need(match != nullptr, "expected one " + type + " track for joint AV");
    return *match;
}

inline std::pair<double, double> track_bounds(const json & stream, const std::string & format,
                                              const std::string & path, const std::string & selector,
                                              const std::string & log) {
    const auto start = seconds(stream, "start_time");
    const auto duration = seconds(stream, "duration");
    if (start && duration && *duration > 0) return {*start, *start + *duration};
    // Match the HF fallback order. Matroska's DURATION tag is a track end
    // timestamp, while the stream duration above is a length.
    if (start && format.find("matroska") != std::string::npos) {
        const auto tag = stream.value("tags", json::object()).value("DURATION", "");
        static const std::regex pattern(R"((\d+):([0-5]\d):([0-5]\d(?:\.\d+)?))");
        std::smatch match;
        if (std::regex_match(tag, match, pattern)) {
            const double end = 3600 * std::stod(match[1]) + 60 * std::stod(match[2]) + std::stod(match[3]);
            if (end > *start) return {*start, end};
        }
    }
    wemm_video::pipe_process scan({"ffprobe", "-v", "error", "-select_streams", selector,
        "-show_packets", "-show_entries", "packet=pts_time,duration_time", "-of", "json", path}, log);
    const auto packets = json::parse(scan.capture()).at("packets");
    std::optional<double> first, last, last_end;
    for (const auto & packet : packets) {
        const auto pts = seconds(packet, "pts_time");
        if (!pts) continue;
        if (!first || *pts < *first) first = pts;
        if (!last || *pts >= *last) {
            last = pts;
            const auto length = seconds(packet, "duration_time");
            last_end = length && *length > 0 ? std::optional<double>(*pts + *length) : std::nullopt;
        }
    }
    wemm_audio::need(first && last_end && *last_end > start.value_or(*first),
                     "missing verifiable " + selector + " track bounds for joint AV");
    return {start.value_or(*first), *last_end};
}

inline av_window probe_av(const std::string & video, bool muxed, const std::string & trace) {
    // Read the container once per request. Keep the PTS scan separate so it
    // can stop at the actual audio window, including for an external track.
    wemm_video::pipe_process probe({"ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,start_time,duration,width,height,avg_frame_rate,nb_frames:"
        "stream_tags=DURATION:format=format_name", "-of", "json", video}, trace + "/av_probe.log");
    const auto info = json::parse(probe.capture());
    const auto format = info.value("format", json::object()).value("format_name", "");
    const auto & visual = single_track(info, "video");
    const auto [start, end] = track_bounds(visual, format, video, "v", trace + "/video_track.log");
    if (!muxed) {
        return {start, end, 0, 360, false, visual};
    }
    const auto [audio_origin, audio_limit] = track_bounds(
        single_track(info, "audio"), format, video, "a", trace + "/audio_track.log");
    const double audio_start = std::max(start, audio_origin);
    const double audio_end = std::min(audio_limit, audio_start + 360);
    wemm_audio::need(std::min(end, audio_end) > audio_start, "no common AV window");
    return {start, end, audio_start, audio_end, true, visual};
}

inline void prepare_av_frames(json & request, const av_window & window, size_t samples,
                              int audio_tokens, double seconds_per_token, const std::string & trace) {
    const double duration = double(samples) / wemm_audio::sample_rate;
    const auto path = request.at("raw_video").get<std::string>();
    const double start = window.muxed ? window.audio_start : window.video_origin;
    const double end = std::min(window.video_end, start + duration);
    wemm_audio::need(end > start, "no video frames in the common AV window");
    const double fps = std::min(1.0, 64 / (end - start));
    const int count = std::clamp(int(std::ceil((end - start) * fps - 1e-7)), 1, 64);
    const int pairs = (count + 1) / 2;
    const int max_pixels = std::min(512 * 1024, (8192 - audio_tokens) * 1024 / pairs);
    wemm_audio::need(max_pixels >= 4096, "not enough visual tokens in the AV budget");

    std::ostringstream stop;
    stop.imbue(std::locale::classic());
    stop << '%' << std::fixed << std::setprecision(6) << end + 1;
    wemm_video::pipe_process probe({"ffprobe", "-v", "error", "-select_streams", "v:0",
        "-read_intervals", stop.str(), "-show_frames", "-show_entries",
        "frame=pts_time,best_effort_timestamp_time,duration_time,pkt_duration_time",
        "-of", "json=compact=1", path}, trace + "/frame_pts.log");
    const auto rows = json::parse(probe.capture(12 * 1024 * 1024)).at("frames");
    std::vector<double> times;
    // When a decoded frame has no timestamp, keep its original frame index.
    // Its start can be inferred from the stream origin or the previous frame's duration.
    std::optional<double> expected_start = window.video_origin;
    for (const auto & row : rows) {
        auto pts = seconds(row, "pts_time");
        if (!pts) pts = seconds(row, "best_effort_timestamp_time");
        if (!pts) pts = expected_start;
        wemm_audio::need(pts && std::isfinite(*pts), "cannot determine video frame timestamp");
        if (*pts >= end) break;
        wemm_audio::need(times.empty() || *pts > times.back(), "video PTS must increase strictly");
        times.push_back(*pts);

        auto duration = seconds(row, "duration_time");
        if (!duration) duration = seconds(row, "pkt_duration_time"); // Older FFprobe versions.
        expected_start = duration && *duration > 0 ? std::optional<double>(*pts + *duration) : std::nullopt;
    }
    wemm_audio::need(!times.empty(), "no decoded video PTS in the AV window");
    std::vector<int64_t> indices;
    auto next = times.begin();
    for (int i = 0; i < count; ++i) {
        const double wanted = start + i / fps;
        next = std::lower_bound(next, times.end(), wanted);
        auto chosen = next;
        if (next != times.begin() && (next == times.end() ||
            (*(next - 1) >= start && wanted - *(next - 1) < *next - wanted))) {
            chosen = next - 1;
        }
        wemm_audio::need(chosen != times.end() && *chosen >= start && std::abs(*chosen - wanted) <= 1 / fps,
                         "video frame does not cover the AV sampling grid");
        indices.push_back(chosen - times.begin());
    }
    if (indices.size() % 2) indices.push_back(indices.back());
    std::vector<double> stamps;
    std::vector<int> groups;
    const float audio_scale = float(2 / fps / seconds_per_token);
    int previous = 0;
    for (int i = 0; i < pairs; ++i) {
        stamps.push_back((times[indices[2 * i]] + times[indices[2 * i + 1]]) / 2 -
                         (window.muxed ? 0 : window.video_origin));
        const int boundary = i + 1 == pairs ? audio_tokens : std::min(audio_tokens, int((i + 1) * audio_scale));
        groups.push_back(boundary - previous);
        previous = boundary;
    }
    request["frame_indices"] = indices;
    request["pair_timestamps"] = stamps;
    request["pair_audio_tokens"] = groups;
    request["frame_resize_max_pixels"] = max_pixels;
}

} // namespace wemm_embedding
