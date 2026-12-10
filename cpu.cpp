#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <omp.h>

#ifdef WITH_CUDA
float gpu_bench(const float*, float*, int, int, int, int);
#endif
constexpr int WARMUP = 3, REPEATS = 11;

__attribute__((noinline, optimize("no-tree-vectorize")))
void scalar_row(const float* x, float* y, int n) {
    float m = x[0];
    for (int j = 1; j < n; ++j) m = std::max(m, x[j]);
    float s = 0.0f;
    for (int j = 0; j < n; ++j) {
        y[j] = std::exp(x[j] - m);
        s += y[j];
    }
    for (int j = 0; j < n; ++j) y[j] /= s;
}

void naive(const float* x, float* y, int m, int n) {
    for (int i = 0; i < m; ++i) scalar_row(x + i*n, y + i*n, n);
}

void parallel(const float* x, float* y, int m, int n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < m; ++i) scalar_row(x + i*n, y + i*n, n);
}

void simd(const float* x, float* y, int m, int n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < m; ++i) {
        const float* a = x + i*n;
        float* b = y + i*n;
        float mx = a[0];
        #pragma omp simd reduction(max:mx)
        for (int j = 1; j < n; ++j) mx = std::max(mx, a[j]);
        float s = 0.0f;
        #pragma omp simd reduction(+:s)
        for (int j = 0; j < n; ++j) {
            b[j] = std::exp(a[j] - mx);
            s += b[j];
        }
        #pragma omp simd
        for (int j = 0; j < n; ++j) b[j] /= s;
    }
}


__attribute__((optimize("no-fast-math", "no-tree-vectorize")))
void reference(const float* x, float* y, int m, int n) {
    for (int i = 0; i < m; ++i) {
        const float* a = x + i*n;
        float* b = y + i*n;
        float mx = *std::max_element(a, a+n);
        float s = 0.0f, c = 0.0f;
        for (int j = 0; j < n; ++j) {
            b[j] = std::exp(a[j]-mx);
            float v = b[j]-c, t = s+v;
            c = (t-s)-v;
            s = t;
        }
        for (int j = 0; j < n; ++j) b[j] /= s;
    }
}

struct Errors { double abs, rel, row; };
__attribute__((optimize("no-fast-math")))
Errors errors(const std::vector<float>& y, const std::vector<float>& ref, int m, int n) {
    Errors e{0,0,0};
    for (int i = 0; i < m; ++i) {
        double sum = 0;
        for (int j = 0; j < n; ++j) {
            size_t k = size_t(i)*n+j;
            if (!std::isfinite(y[k]) || y[k] < 0) throw std::runtime_error("Invalid output");
            double d = std::abs(double(y[k])-ref[k]);
            e.abs = std::max(e.abs,d);
            e.rel = std::max(e.rel,d/std::max(std::abs(double(ref[k])),1e-12));
            sum += y[k];
        }
        e.row = std::max(e.row,std::abs(sum-1));
    }
    return e;
}

template<class F> double bench(F f) {
    for (int i = 0; i < WARMUP; ++i) f();
    std::vector<double> times;
    for (int i = 0; i < REPEATS; ++i) {
        auto a = std::chrono::steady_clock::now();
        f();
        auto b = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double,std::milli>(b-a).count());
    }
    std::sort(times.begin(),times.end());
    return times[times.size()/2];
}

int main(int argc, char** argv) {
    int physical = argc > 1 ? std::max(1,std::atoi(argv[1])) : 1;
    bool smoke = argc > 2;
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);
    std::ofstream out("measurements.csv"), scale("scaling.csv");
    out << "M,N,version,threads,time_ms,max_abs,max_rel,max_row_error\n" << std::setprecision(12);
    scale << "M,N,threads,time_ms,speedup\n" << std::setprecision(12);
    std::vector<std::pair<int,int>> shapes;
    for (int n : {128,256,512,1024,2048,4096,8192}) shapes.emplace_back(1024,n);
    for (int m : {128,256,512,2048,4096,8192}) shapes.emplace_back(m,1024);
    if (smoke) shapes = {{7,33},{1024,128}};
    for (auto [m,n] : shapes) {
        size_t count = size_t(m)*n;
        std::vector<float> x(count), y(count), ref(count);
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-8.0f,8.0f);
        for (float& v : x) v = dist(rng);
        reference(x.data(),ref.data(),m,n);
        auto record = [&](const char* name,int threads,double t) {
            auto e = errors(y,ref,m,n);
            out << m << ',' << n << ',' << name << ',' << threads << ',' << t << ',' << e.abs << ',' << e.rel << ',' << e.row << '\n';
            out.flush();
            if(e.abs>1e-5 || e.rel>1e-4 || e.row>1e-4) throw std::runtime_error("Accuracy threshold exceeded");
        };
        record("Naive",1,bench([&]{naive(x.data(),y.data(),m,n);}));
#ifndef WITH_CUDA
        for(int p : {1,2,4}) {
            int actual = 0;
            #pragma omp parallel num_threads(p)
            {
                #pragma omp single
                actual = omp_get_num_threads();
            }
            if(actual != p) throw std::runtime_error("OpenMP thread count differs from requested");
            const char* name = p==1?"OMP 1":p==2?"OMP 2":"OMP 4";
            record(name,p,bench([&]{parallel(x.data(),y.data(),m,n,p);}));
        }
        record("OMP+SIMD",4,bench([&]{simd(x.data(),y.data(),m,n,4);}));
#else
        record("CUDA",256,gpu_bench(x.data(),y.data(),m,n,WARMUP,REPEATS));
#endif
        std::cout << "Completed " << m << 'x' << n << std::endl;
#ifndef WITH_CUDA
        if(m==1024 && (n==128 || n==1024 || n==8192)) {
            double base = 0;
            for(int p=1;p<=physical;++p) {
                double t = bench([&]{parallel(x.data(),y.data(),m,n,p);});
                if(p==1) base=t;
                scale << m << ',' << n << ',' << p << ',' << t << ',' << base/t << '\n';
            }
            scale.flush();
        }
#endif
    }
}
