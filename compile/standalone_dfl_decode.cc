// Portable decoder for A's six raw TACHY heads. No board I/O or vendor ABI here.
// Input order is box8, box16, box32, cls8, cls16, cls32 (NHWC little-endian f32).
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

struct Box { float x1, y1, x2, y2, score; int cls; };

float iou(const Box& a,const Box& b) {
    const auto area=[](const Box& x){return std::max(0.f,x.x2-x.x1)*std::max(0.f,x.y2-x.y1);};
    const float inter=std::max(0.f,std::min(a.x2,b.x2)-std::max(a.x1,b.x1))*
        std::max(0.f,std::min(a.y2,b.y2)-std::max(a.y1,b.y1));
    const float denom=area(a)+area(b)-inter;
    return denom>0 ? inter/denom : 0.f;
}

float dfl(const float* x) {
    const float peak=*std::max_element(x,x+16);
    float sum=0.f, weighted=0.f;
    for(int i=0;i<16;++i) {
        const float v=std::exp(x[i]-peak);
        sum+=v;
        weighted+=i*v;
    }
    return weighted/sum;
}

std::vector<Box> decode(const std::vector<float>& x, int h, int w) {
    const std::array<int,3> strides{8,16,32};
    std::array<size_t,6> offsets{};
    size_t n=0;
    for(int i=0;i<6;++i) {
        offsets[i]=n;
        n+=size_t(h/strides[i%3])*(w/strides[i%3])*(i<3 ? 64 : 4);
    }
    if(x.size()!=n || !std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}))
        throw std::invalid_argument("Wrong or nonfinite head payload");
    std::vector<Box> candidates, kept;
    for(int i=0;i<3;++i) {
        const int stride=strides[i], cols=w/stride, rows=h/stride;
        for(int j=0;j<cols*rows;++j) {
            const auto* c=x.data()+offsets[i+3]+4*j;
            const auto* best=std::max_element(c,c+4);
            const float prob=1.f/(1.f+std::exp(-std::clamp(*best,-40.f,40.f)));
            if(prob<.25f)continue;
            const auto* b=x.data()+offsets[i]+64*j;
            const float sx=j%cols+.5f, sy=j/cols+.5f;
            candidates.push_back({(sx-dfl(b))*stride,(sy-dfl(b+16))*stride,
                (sx+dfl(b+32))*stride,(sy+dfl(b+48))*stride,prob,int(best-c)});
        }
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const Box& a,const Box& b){return a.score>b.score;});
    for(const auto& b:candidates) {
        if(std::none_of(kept.begin(),kept.end(),[&](const Box& a){return a.cls==b.cls && iou(a,b)>.5f;}))
            kept.push_back(b);
        if(kept.size()==100)break;
    }
    return kept;
}

int main(int argc,char** argv) {
    try {
        if(argc!=4)throw std::invalid_argument("usage: standalone_dfl_decode raw.f32 height width");
        const int h=std::stoi(argv[2]), w=std::stoi(argv[3]);
        if(h<32 || w<32 || h>4096 || w>4096 || h%32 || w%32)
            throw std::invalid_argument("Unsupported input geometry");
        std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
        const auto bytes=f.tellg();
        const size_t expected=size_t(h/8)*(w/8)+size_t(h/16)*(w/16)+size_t(h/32)*(w/32);
        if(bytes!=std::streamoff(expected*68*sizeof(float)))
            throw std::invalid_argument("Wrong input byte length");
        std::vector<float> input(expected*68);
        f.seekg(0);
        if(!f.read(reinterpret_cast<char*>(input.data()),bytes))throw std::runtime_error("Failed to read logits");
        std::cout<<std::setprecision(9);
        for(const auto& b:decode(input,h,w))
            std::cout<<b.cls<<','<<b.score<<','<<b.x1<<','<<b.y1<<','<<b.x2<<','<<b.y2<<'\n';
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 2;
    }
}
