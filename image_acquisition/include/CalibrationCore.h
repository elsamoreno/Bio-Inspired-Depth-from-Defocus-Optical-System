#pragma once
#include "DistanceCalibration.h"
#include "CenterROI.h"
#include "FocusPeakInterpolation.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace calibration {
namespace fs = std::filesystem;
using Row = std::map<std::string,std::string>;
struct FrameScore { double score; int width, height; };
struct Frame { int index; fs::path path; };
inline std::string clean(std::string s) {
    if (!s.empty() && s.back()=='\r') s.pop_back();
    if (s.compare(0,3,"\xef\xbb\xbf")==0) s.erase(0,3);
    return s;
}
inline std::string quote(const std::string& s) {
    std::string out="\""; for(char c:s) { if(c=='\"') out+='\"'; out+=c; } return out+'\"';
}
inline std::vector<std::string> csv(const std::string& input) {
    std::vector<std::string> out; std::string field; bool quoted=false;
    for (std::size_t i=0;i<input.size();++i) {
        char c=input[i];
        if(c=='\"') {
            if(quoted && i+1<input.size() && input[i+1]=='\"') { field+='\"'; ++i; }
            else quoted=!quoted;
        } else if(c==',' && !quoted) { out.push_back(field); field.clear(); }
        else field+=c;
    }
    if(quoted) throw std::runtime_error("Unclosed CSV quote");
    out.push_back(field); return out;
}
inline int integer(const std::string& s) {
    std::size_t n=0; int v=std::stoi(s,&n); if(n!=s.size()) throw std::runtime_error("Invalid integer: "+s); return v;
}
inline std::ifstream input(const fs::path& p) {
    std::ifstream in(p); if(!in) throw std::runtime_error("Cannot read "+p.string()); return in;
}
inline std::ofstream output(const fs::path& p) {
    std::ofstream out(p); if(!out) throw std::runtime_error("Cannot write "+p.string());
    out.exceptions(std::ios::badbit|std::ios::failbit); out << std::setprecision(15); return out;
}
inline std::vector<Frame> scan(const fs::path& run,int z) {
    auto cfgFile=input(run/"scan_settings.txt"); Row cfg; std::string line;
    while(std::getline(cfgFile,line)) { line=clean(line); auto i=line.find('='); if(i!=std::string::npos) cfg[line.substr(0,i)]=line.substr(i+1); }
    const Row expected={{"mode","canon"},{"run_type","reference"},{"reference_method","fixed_range"},
        {"reference_distance_mm",std::to_string(z)},{"initial_movements","12"},{"initial_direction","n"},{"initial_step","l"},
        {"image_count","62"},{"movements_per_image","1"},{"scan_direction","f"},{"scan_step","m"},
        {"initial_command_interval_ms","500"},{"initial_settling_ms","500"},{"scan_command_interval_ms","500"},{"scan_settling_ms","500"}};
    for(const auto& [key,value]:expected) { auto i=cfg.find(key); if(i==cfg.end()||i->second!=value) throw std::runtime_error("Incompatible setting: "+key+" (expected "+value+")"); }
    auto in=input(run/"capture_results.csv"); if(!std::getline(in,line)) throw std::runtime_error("Empty capture CSV");
    auto names=csv(clean(line)); std::map<int,Frame> frames; std::set<int> indices; std::set<fs::path> paths;
    while(std::getline(in,line)) {
        line=clean(line); if(line.empty()) continue; auto values=csv(line);
        if(values.size()!=names.size()) throw std::runtime_error("Incorrect CSV column count");
        Row r; for(std::size_t i=0;i<names.size();++i) r.emplace(names[i],values[i]);
        auto num=[&](const char* k){return integer(r.at(k));}; int k=num("medium_counter"); int i=num("image_index");
        if(k<0||k>61||num("reference_distance_mm")!=z||r.at("capture_status")!="saved"||num("small_counter")!=0||num("large_counter")!=0||num("zero_large_counter")!=-12||num("zero_small_counter")!=0||num("zero_medium_counter")!=0||(r.at("focus_phase")!="scan"&&r.at("focus_phase")!="initial_zero")) throw std::runtime_error("Incompatible capture at counter "+std::to_string(k));
        std::string filename=r.at("saved_filename"); std::replace(filename.begin(),filename.end(),'\\','/');
        fs::path path=run/fs::path(filename); if(filename.empty()||!fs::is_regular_file(path)) throw std::runtime_error("Missing image: "+path.string());
        if(!indices.insert(i).second||!paths.insert(path.lexically_normal()).second||!frames.emplace(k,Frame{i,path}).second) throw std::runtime_error("Duplicate capture index, file or counter");
    }
    if(frames.size()!=62) throw std::runtime_error("Expected 62 distinct medium counters (0-61)");
    std::vector<Frame> result; for(const auto& [k,f]:frames) result.push_back(f); return result;
}
inline double median(std::vector<double> v) {
    std::sort(v.begin(),v.end()); auto n=v.size(); return n%2?v[n/2]:(v[n/2-1]+v[n/2])/2.0;
}
inline fs::path newFolder(const fs::path& base) {
    fs::create_directories(base);
    auto stamp=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    for(int i=0;i<1000;++i) { auto p=base/("calibration_"+std::to_string(stamp)+"_"+std::to_string(i)); if(fs::create_directory(p)) return p; }
    throw std::runtime_error("Cannot create unique calibration directory");
}
// Save both models and identical interior leave-one-out validation folds.
inline void writeCalibration(const fs::path& out, const CalibrationPoints& points,
                             const std::string& source, const std::string& roiMode="full_frame", int width=0, int height=0) {
    if (points.size()<3) throw std::runtime_error("Need at least three distances for validation");
    for(std::size_t i=0;i<points.size();++i) {
        auto [k,z]=points[i];
        if(!std::isfinite(k)||!std::isfinite(z)||k<0||k>61||z<=0||
           (i>0&&(k<=points[i-1].first||z<=points[i-1].second)))
            throw std::runtime_error("Calibration points must be strictly increasing");
    }
    const auto model=fitReciprocalDistance(points);
    auto loo=output(out/"leave_one_out.csv");
    loo<<"distance_mm,medium_counter,predicted_mm,error_mm,reciprocal_predicted_mm,reciprocal_error_mm\n";
    double squared=0,absolute=0,rsquared=0,rabsolute=0;
    for(std::size_t i=1;i+1<points.size();++i) {
        auto [k,z]=points[i]; auto [a,z0]=points[i-1]; auto [b,z1]=points[i+1];
        const double pred=z0+(k-a)*(z1-z0)/(b-a), err=pred-z;
        auto training=points; training.erase(training.begin()+i);
        const double rpred=fitReciprocalDistance(training).estimate(k), rerr=rpred-z;
        loo<<z<<','<<k<<','<<pred<<','<<err<<','<<rpred<<','<<rerr<<'\n';
        squared+=err*err; absolute+=std::abs(err); rsquared+=rerr*rerr; rabsolute+=std::abs(rerr);
    }
    loo.close();
    const double n=static_cast<double>(points.size()-2);
    {
        auto report=output(out/"calibration_model.txt");
        report<<"peak_method=log_quadratic_3point\n"
              <<"sharpness_metric=tenengrad_sobel_3x3_mean_squared\n"
              <<"protocol=12_large_near_61_medium_far_500_500ms\n"
              <<"roi_mode="<<roiMode<<'\n'
              <<"image_width="<<width<<"\nimage_height="<<height<<'\n'
              <<"source="<<source<<'\n'
              <<"reciprocal_a="<<model.a<<"\nreciprocal_b="<<model.b<<'\n'
              <<"interior_loo_count="<<n<<'\n'
              <<"linear_loo_rmse_mm="<<std::sqrt(squared/n)<<"\nlinear_loo_mae_mm="<<absolute/n<<'\n'
              <<"reciprocal_loo_rmse_mm="<<std::sqrt(rsquared/n)<<"\nreciprocal_loo_mae_mm="<<rabsolute/n<<'\n';
    }
    // Publish the table last, so incomplete/invalid calibrations aren't offered.
    auto path=out/"calibration.csv";
    { auto table=output(path); table<<"medium_counter,distance_mm\n"; for(auto [k,z]:points) table<<k<<','<<z<<'\n'; }
    DistanceCalibration check(path);
    std::cout<<"Interior leave-one-out (not independent validation):\n"
             <<"Piecewise linear RMSE: "<<std::sqrt(squared/n)<<" mm, MAE: "<<absolute/n<<" mm\n"
             <<"Reciprocal RMSE: "<<std::sqrt(rsquared/n)<<" mm, MAE: "<<rabsolute/n<<" mm\n"
             <<"Calibration: "<<path.string()<<'\n';
}
// Returns 2 if the data cannot support a unique monotone calibration.
template<class Scorer> int calibrate(const fs::path& root,const fs::path& destination,Scorer score, bool central=false) {
    std::map<int,fs::path> folders;
    for(const auto& e:fs::directory_iterator(root)) if(e.is_directory()) {
        auto s=e.path().filename().string(); if(s.size()>2&&s.substr(s.size()-2)=="mm") {
            auto n=s.substr(0,s.size()-2); if(n.find_first_not_of("0123456789")==std::string::npos) {int z=integer(n); if(z>0&&!folders.emplace(z,e.path()).second) throw std::runtime_error("Duplicate distance folder");}
        }
    }
    if(folders.size()<3) throw std::runtime_error("Need at least three known-distance calibration folders");
    auto out=newFolder(destination); std::cout << "Output: " << out.string() << std::endl;
    auto curves=output(out/"sharpness_curves.csv"); curves<<"distance_mm,run,image_index,medium_counter,tenengrad,roi_x,roi_y,roi_width,roi_height\n";
    auto peaks=output(out/"run_peaks.csv"); peaks<<"distance_mm,run,peak_medium_counter,peak_score,confidence,roi_x,roi_y,roi_width,roi_height,interpolated_medium_counter\n";
    auto skipped=output(out/"skipped_runs.csv"); skipped<<"distance_mm,run,reason\n";
    std::vector<std::pair<double,double>> points;
    auto summary=output(out/"distance_peaks.csv"); summary<<"distance_mm,median_interpolated_medium_counter,valid_runs\n";
    int imageWidth=0,imageHeight=0;
    for(const auto& [z,folder]:folders) {
        std::vector<fs::path> runs; for(const auto& e:fs::directory_iterator(folder)) if(e.is_directory()&&e.path().filename().string().rfind("run_",0)==0) runs.push_back(e.path());
        if(runs.empty()&&fs::is_regular_file(folder/"capture_results.csv")) runs.push_back(folder);
        if(runs.empty()) skipped<<z<<','<<quote(folder.string())<<",no run folders found\n";
        std::sort(runs.begin(),runs.end()); std::vector<double> ks;
        for(const auto& run:runs) {
            try {
                auto frames=scan(run,z); std::vector<double> scores; int w=0,h=0;
                std::cout<<'\n'<<z<<" mm | "<<run.filename().string()<<": analysing 62 "<<(central?"central-ROI":"full-frame")<<" images"<<std::endl;
                for(std::size_t k=0;k<frames.size();++k) {
                    auto s=score(frames[k].path); if(k==0){w=s.width;h=s.height;}
                    if(w<=0||h<=0||w!=s.width||h!=s.height||!std::isfinite(s.score)||s.score<0) throw std::runtime_error("Invalid score or image dimensions");
                    if(imageWidth>0&&(w!=imageWidth||h!=imageHeight)) throw std::runtime_error("Image resolution differs from other calibration stacks");
                    scores.push_back(s.score);
                    const auto r=central?centerRect(w,h):CenterRect{0,0,w,h};
                    curves<<z<<','<<quote(run.string())<<','<<frames[k].index<<','<<k<<','<<s.score<<','<<r.x<<','<<r.y<<','<<r.w<<','<<r.h<<'\n';
                    if((k+1)%10==0||k+1==frames.size()) std::cout<<"  "<<k+1<<"/62"<<std::endl;
                }
                auto best=(std::max_element)(scores.begin(),scores.end()); int k=static_cast<int>(best-scores.begin()); double peak=*best;
                double conf=peak>0?(peak-std::accumulate(scores.begin(),scores.end(),0.0)/scores.size())/peak:0;
                if(k==0||k==61) throw std::runtime_error("Peak at scan boundary");
                if(std::count(scores.begin(),scores.end(),peak)>1) throw std::runtime_error("Tied maximum sharpness scores");
                if(conf<0.15) throw std::runtime_error("Weak peak confidence (below 0.15)");
                const double fractional=interpolateLogFocusPeak(k,scores[k-1],peak,scores[k+1]);
                const auto r=central?centerRect(w,h):CenterRect{0,0,w,h};
                peaks<<z<<','<<quote(run.string())<<','<<k<<','<<peak<<','<<conf<<','<<r.x<<','<<r.y<<','<<r.w<<','<<r.h<<','<<fractional<<'\n';
                imageWidth=w; imageHeight=h;
                ks.push_back(fractional); std::cout<<"Peak counter "<<k<<" | interpolated "<<fractional<<" | score "<<peak<<" | confidence "<<conf<<std::endl;
            } catch(const std::ios_base::failure&) { throw; }
              catch(const std::exception& e) { skipped<<z<<','<<quote(run.string())<<','<<quote(e.what())<<'\n'; std::cout<<"SKIPPED: "<<e.what()<<std::endl; }
        }
        if(!ks.empty()) {
            double k=median(ks); points.emplace_back(k,z);
            summary<<z<<','<<k<<','<<ks.size()<<'\n';
        } else summary<<z<<",,0\n";
    }
    bool valid=points.size()==folders.size(); for(std::size_t i=1;i<points.size();++i) if(points[i].first<=points[i-1].first) valid=false;
    if(!valid) { std::cout<<"No calibration.csv: missing valid distances or repeated/non-increasing counters. Review diagnostic CSVs."<<std::endl; return 2; }
    curves.close(); peaks.close(); skipped.close(); summary.close();
    writeCalibration(out, points, central?"central ROI Tenengrad from validated reference stacks":"full-frame Tenengrad recomputed from validated reference stacks", central?centerROIProtocol:"full_frame", imageWidth, imageHeight);
    return 0;
}
}
