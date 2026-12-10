#pragma once
#include "native_video.h"
#include <complex>
#include <limits>
#include <numeric>

namespace wemm_audio {
using json = nlohmann::ordered_json;
constexpr int sample_rate = 16000, segment_samples = 480000;
constexpr int mel_frames = 3000, fft_size = 400, hop = 160;

inline void need(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

inline void write_floats(const std::string & path, const std::vector<float> & values) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(float));
    out.close(); need(bool(out), "Cannot save native audio evidence: " + path);
}

inline std::vector<float> resample_standalone(const std::vector<float> & source, int rate) {
    if (rate == sample_rate) return source;
    const int divisor = std::gcd(rate, sample_rate);
    const int input_stride = rate / divisor;
    const int phases = sample_rate / divisor;
    const double base = std::min(input_stride, phases) * 0.99;
    const float pi = float(std::acos(-1.0));
    struct filter { int begin; std::vector<float> weights; };
    std::vector<filter> bank(phases);
    for (int phase = 0; phase < phases; ++phase) {
        const double interval = double(phase) / phases;
        const int begin = int(std::floor((interval - 6 / base) * input_stride));
        const int end = int(std::ceil((interval + 6 / base) * input_stride));
        bank[phase].begin = begin;
        for (int tap = begin; tap <= end; ++tap) {
            const float t = std::clamp((float(tap) / input_stride - float(phase) / phases) * float(base),
                                       -6.0f, 6.0f);
            const float angle = t * pi;
            const float window = std::cos(angle / 12);
            bank[phase].weights.push_back((angle == 0 ? 1 : std::sin(angle) / angle) *
                                          window * window * float(base / input_stride));
        }
    }
    const size_t count = (source.size() * phases + input_stride - 1) / input_stride;
    std::vector<float> result(count);
    for (size_t output = 0; output < count; ++output) {
        const auto & kernel = bank[output % phases];
        const int64_t begin = int64_t(output / phases) * input_stride + kernel.begin;
        float value = 0;
        for (size_t i = 0; i < kernel.weights.size(); ++i) {
            const int64_t index = begin + int64_t(i);
            if (index >= 0 && size_t(index) < source.size())
                value += source[index] * kernel.weights[i];
        }
        result[output] = value;
    }
    return result;
}

inline float pcm16_roundtrip(float value) {
    return float(std::clamp(std::floor(double(value) * 32768.0), -32768.0, 32767.0) / 32768.0);
}

inline std::vector<float> decode_standalone(const std::string & source, const std::string & directory) {
    wemm_video::pipe_process probe({"ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels", "-of", "json", source}, directory + "/audio_probe.log");
    const auto info = json::parse(probe.capture()).at("streams").at(0);
    const int rate = std::stoi(info.at("sample_rate").get<std::string>());
    const int channels = info.at("channels");
    need(rate > 0 && rate <= 384000 && channels > 0 && channels <= 64, "invalid native audio format");
    wemm_video::pipe_process process({"ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
        "-i", source, "-t", "361", "-map", "0:a:0", "-vn", "-threads", "1",
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"}, directory + "/audio_decode.log");
    std::vector<float> mono;
    std::vector<float> buffer(size_t(channels) * 4096);
    const size_t sample_bytes = sizeof(float) * channels;
    for (;;) {
        const size_t bytes = process.read_bytes(reinterpret_cast<uint8_t *>(buffer.data()), buffer.size() * sizeof(float));
        if (bytes == 0) break;
        need(bytes % sample_bytes == 0, "incomplete native audio channels");
        for (size_t sample = 0; sample < bytes / sizeof(float); sample += channels) {
            const auto * row = buffer.data() + sample;
            const float mean = std::accumulate(row, row + channels, 0.0f) / channels;
            need(std::isfinite(mean), "nonfinite native audio");
            mono.push_back(mean);
        }
    }
    process.finish();
    need(!mono.empty(), "audio has no samples");
    auto result = resample_standalone(mono, rate);
    result.resize(std::min<size_t>(result.size(), sample_rate * 360));
    std::transform(result.begin(), result.end(), result.begin(), pcm16_roundtrip);
    return result;
}

// Keep the release's float decode -> libsndfile PCM16 -> float roundtrip. Direct
// ffmpeg pcm_s16le output rounds differently around quantization boundaries.
inline std::vector<float> decode(const std::string & source, const std::string & directory,
                                 bool pcm16=true, double start=0, double end=0, bool absolute_pts=false) {
    if (pcm16) return decode_standalone(source, directory);
    std::vector<std::string> command={"ffmpeg","-nostdin","-v","error","-threads","1"};
    if (absolute_pts) command.push_back("-copyts");
    command.insert(command.end(), {"-i",source,"-map","0:a:0","-vn"});
    if (end > start) {
        command.insert(command.end(), {"-af", "aresample=16000:osf=flt:ochl=mono,atrim=start=" +
            std::to_string(start) + ":end=" + std::to_string(end)});
    }
    command.insert(command.end(), {"-ac","1","-ar","16000","-threads","1",
        "-f","f32le","-acodec","pcm_f32le","pipe:1"});
    wemm_video::pipe_process process(command,directory+"/audio_decode.log");
    std::vector<float> result;
    std::array<uint8_t,65536> bytes;
    for (;;) {
        size_t n=process.read_bytes(bytes.data(),bytes.size());
        if (!n) break;
        need(n%sizeof(float)==0,"Incomplete float PCM decoder output");
        need(result.size()+n/4 <= size_t(sample_rate)*60*60*8,"Audio exceeds explicit eight-hour input limit");
        for (size_t i=0;i<n;i+=sizeof(float)) {
            float x; std::memcpy(&x,bytes.data()+i,sizeof(float));
            need(std::isfinite(x),"Nonfinite decoded audio");
            result.push_back(x);
        }
    }
    process.finish();need(!result.empty(),"Audio has no samples");return result;
}

class logmel {
    using z = std::complex<double>;
    std::array<z,fft_size> roots;
    std::array<float,fft_size> window;
    int mel_bins;
    std::vector<std::array<float,201>> filters;

    static double to_mel(double hz) {
        return hz < 1000.0 ? hz/(200.0/3.0) : 15.0+std::log(hz/1000.0)/(std::log(6.4)/27.0);
    }
    static double to_hz(double mel) {
        return mel < 15.0 ? mel*(200.0/3.0) : 1000.0*std::exp((mel-15.0)*(std::log(6.4)/27.0));
    }
    void fft(const z * input, int stride, z * out, int n) const {
        if (n==1) { out[0]=input[0]; return; }
        const int radix=n%2==0?2:5, m=n/radix;
        std::array<z,fft_size> temporary;
        for(int r=0;r<radix;++r) fft(input+r*stride,stride*radix,temporary.data()+r*m,m);
        for(int k=0;k<n;++k) {
            z sum(0,0);
            for(int r=0;r<radix;++r) sum+=temporary[r*m+k%m]*roots[(r*k*(fft_size/n))%fft_size];
            out[k]=sum;
        }
    }
public:
    explicit logmel(int bins=128) : mel_bins(bins), filters(bins) {
        need(bins==80 || bins==128,"Expected 80 or 128 Whisper mel bins");
        const double pi=std::acos(-1.0);
        for(int i=0;i<fft_size;++i) {
            roots[i]=std::polar(1.0,-2*pi*i/fft_size);
            window[i]=float(0.5*(1-std::cos(2*pi*i/fft_size)));
        }
        std::vector<double> hz(mel_bins+2);
        for(int i=0;i<mel_bins+2;++i) hz[i]=to_hz(to_mel(8000.0)*i/(mel_bins+1));
        for(int m=0;m<mel_bins;++m) for(int k=0;k<=fft_size/2;++k) {
            double frequency=double(k)*sample_rate/fft_size;
            double lower=(frequency-hz[m])/(hz[m+1]-hz[m]);
            double upper=(hz[m+2]-frequency)/(hz[m+2]-hz[m+1]);
            filters[m][k]=float(std::max(0.0,std::min(lower,upper))*2.0/(hz[m+2]-hz[m]));
        }
    }

    std::vector<float> segment(const float * input, size_t length) const {
        need(length>0 && length<=segment_samples,"Invalid audio segment length");
        std::vector<float> padded(segment_samples,0.0f);
        std::copy(input,input+length,padded.begin());
        std::vector<float> result(size_t(mel_bins)*mel_frames);
        float maximum=-std::numeric_limits<float>::infinity();
        std::array<z,fft_size> frame, spectrum;
        std::array<float,201> power;
        // STFT center=True uses reflection at both edges of the padded 30s
        // segment. The final STFT frame is dropped, leaving exactly 3000.
        for(int t=0;t<mel_frames;++t) {
            for(int i=0;i<fft_size;++i) {
                int index=t*hop+i-fft_size/2;
                if(index<0) index=-index;
                if(index>=segment_samples) index=2*segment_samples-2-index;
                frame[i]=z(float(padded[index]*window[i]),0);
            }
            fft(frame.data(),1,spectrum.data(),fft_size);
            for(int k=0;k<=200;++k) {
                // torch.stft returns complex64 before abs().pow(2).
                const float re=float(spectrum[k].real()), im=float(spectrum[k].imag());
                const float magnitude=std::hypot(re,im);
                power[k]=magnitude*magnitude;
            }
            for(int m=0;m<mel_bins;++m) {
                float sum=0;
                for(int k=0;k<=200;++k) sum+=power[k]*filters[m][k];
                float value=std::log10(std::max(sum,1e-10f));
                result[size_t(m)*mel_frames+t]=value;maximum=std::max(maximum,value);
            }
        }
        for(auto & x:result) x=(std::max(x,maximum-8.0f)+4.0f)/4.0f;
        return result;
    }
};

struct prepared {
    size_t samples=0;
    std::vector<std::vector<float>> segments;
    json metadata;
};

inline prepared preprocess(const std::string & source,const std::string & directory,bool save,int tokens_per_segment=300,int mel_bins=128,
                           bool pcm16=true,double start=0,double end=0,bool absolute_pts=false) {
    auto samples=decode(source,directory,pcm16,start,end,absolute_pts);
    prepared result;result.samples=samples.size();
    if(save) write_floats(directory+"/audio_pcm16.f32",samples);
    samples.resize(std::max<size_t>(sample_rate,samples.size()),0.0f);
    logmel extractor(mel_bins);
    for(size_t offset=0;offset<samples.size();offset+=segment_samples) {
        result.segments.push_back(extractor.segment(samples.data()+offset,std::min<size_t>(segment_samples,samples.size()-offset)));
        if(save) write_floats(directory+"/audio_mel_"+std::to_string(result.segments.size()-1)+".f32",result.segments.back());
    }
    result.metadata={{"source",source},{"sample_rate",sample_rate},{"decoded_samples",result.samples},
        {"duration",double(result.samples)/sample_rate},{"segments",result.segments.size()},
        {"tokens_per_segment",tokens_per_segment},{"audio_tokens",tokens_per_segment*result.segments.size()},
        {"protocol","release_pcm16_whisper30_qformer_v1"},{"native_audio_preprocessing",true}};
    return result;
}

inline std::vector<int64_t> timestamp_groups(int64_t count,double duration,double interval,double seconds_per_token=0.1) {
    need(count>0 && duration>0 && std::isfinite(duration) && interval>0 && std::isfinite(interval),"Invalid audio timestamp grouping");
    need(std::isfinite(seconds_per_token) && seconds_per_token>0,"Invalid checkpoint audio token duration");
    duration=std::min(duration,count*seconds_per_token);
    const int64_t effective=std::max<int64_t>(1,std::min<int64_t>(count,std::ceil(duration/seconds_per_token-1e-9)));
    const int64_t groups=std::max<int64_t>(1,std::ceil(duration*(1/interval)-1e-9));
    std::vector<int64_t> sizes(groups,effective/groups);
    const int64_t remainder=effective%groups;
    if(remainder) for(int64_t i=1;i<=remainder;++i) ++sizes[std::min<int64_t>(groups-1,std::floor(i*(double(groups)/remainder))-1)];
    sizes.back()+=count-effective;
    return sizes;
}
} // namespace wemm_audio
