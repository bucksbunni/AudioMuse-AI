#!/usr/bin/env python3
"""
Intel GPU Status Verification Script

Checks:
1) SYCL/Level Zero GPU visibility via dpctl
2) sklearnex availability
3) KMeans/DBSCAN/PCA run under sklearnex GPU offload

Usage:
  docker exec <container> python3 /app/test/test_gpu_status_intel.py
"""

import sys

def print_header(title):
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")

def print_result(name, success, details=""):
    status = "PASS" if success else "FAIL"
    symbol = "[OK]" if success else "[X]"
    print(f"  {symbol} {status}: {name}")
    if details:
        print(f"         {details}")

def test_dpctl_devices():
    print_header("1. SYCL / dpctl devices")
    try:
        import dpctl
        gpus = [d for d in dpctl.get_devices() if d.device_type == 'gpu']
        if not gpus:
            print_result("SYCL GPU devices", False, "no GPU devices visible via dpctl")
            return False
        try:
            with dpctl.device_context(gpus[0]):
                pass
        except Exception as e:
            print_result("device context", False, str(e))
            return False
        print_result("SYCL GPU devices", True, f"{len(gpus)} device(s): {[d.name for d in gpus]}")
        return True
    except Exception as e:
        print_result("dpctl import", False, str(e))
        return False


def test_sklearnex_offload():
    print_header("2. sklearnex GPU offload")
    try:
        from sklearnex import patch_sklearn, config_context
        patch_sklearn()
        from sklearn.cluster import KMeans, DBSCAN
        from sklearn.decomposition import PCA
        import numpy as np
        X = np.random.RandomState(0).randn(200, 16).astype('float32')
        with config_context(target_offload="gpu:0"):
            KMeans(n_clusters=5, n_init=5).fit(X)
            DBSCAN(eps=0.5, min_samples=5).fit(X)
            PCA(n_components=8).fit_transform(X)
        print_result("sklearnex offload", True, "KMeans/DBSCAN/PCA executed")
        return True
    except Exception as e:
        print_result("sklearnex offload", False, str(e))
        return False


def main():
    print("\n" + "=" * 60)
    print(" AudioMuse-AI Intel GPU Status Verification")
    print("=" * 60)

    ok1 = test_dpctl_devices()
    ok2 = test_sklearnex_offload()

    print_header("SUMMARY")
    all_ok = ok1 and ok2
    print(f"  {'[OK]' if all_ok else '[X]'} intel_stack")
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
