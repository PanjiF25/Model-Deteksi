"""
Setup Verification Script
Verifikasi bahwa semua dependencies terinstall dengan benar
"""

import sys
import importlib
from pathlib import Path

# Windows-compatible symbols (ASCII-safe)
CHECK = "[OK]"
CROSS = "[X]"
WARN = "[!]"


def check_import(package_name, display_name=None):
    """Check if package dapat diimport"""
    if display_name is None:
        display_name = package_name

    try:
        importlib.import_module(package_name)
        print(f"{CHECK} {display_name}")
        return True
    except ImportError as e:
        print(f"{CROSS} {display_name} - MISSING")
        print(f"  Error: {e}")
        return False


def check_version(package_name, min_version=None):
    """Check package version"""
    try:
        module = importlib.import_module(package_name)
        version = getattr(module, '__version__', 'unknown')

        if min_version and version != 'unknown':
            # Simple version comparison
            current = tuple(map(int, version.split('.')[:2]))
            minimum = tuple(map(int, min_version.split('.')[:2]))

            if current >= minimum:
                print(f"{CHECK} {package_name} (v{version})")
                return True
            else:
                print(f"{WARN} {package_name} (v{version}) - outdated (need >= {min_version})")
                return False
        else:
            print(f"{CHECK} {package_name} (v{version})")
            return True

    except Exception as e:
        print(f"{CROSS} {package_name} - ERROR: {e}")
        return False


def check_directories():
    """Check if required directories exist"""
    base_dir = Path(__file__).parent.parent
    required_dirs = [
        'notebooks',
        'data/raw',
        'data/processed',
        'models',
        'src'
    ]

    print("\nChecking Directories:")
    print("="*60)

    all_exist = True
    for dir_path in required_dirs:
        full_path = base_dir / dir_path
        if full_path.exists():
            print(f"{CHECK} {dir_path}/")
        else:
            print(f"{CROSS} {dir_path}/ - MISSING")
            all_exist = False

    return all_exist


def check_files():
    """Check if required files exist"""
    base_dir = Path(__file__).parent.parent
    required_files = [
        'requirements.txt',
        'README.md',
        'notebooks/train_model.ipynb',
        'src/inference.py',
        'src/utils.py'
    ]

    print("\nChecking Required Files:")
    print("="*60)

    all_exist = True
    for file_path in required_files:
        full_path = base_dir / file_path
        if full_path.exists():
            size = full_path.stat().st_size
            print(f"{CHECK} {file_path} ({size:,} bytes)")
        else:
            print(f"{CROSS} {file_path} - MISSING")
            all_exist = False

    return all_exist


def main():
    """Main verification function"""
    print("="*60)
    print("MODEL DETEKSI KEAMANAN ATM - SETUP VERIFICATION")
    print("="*60)

    # Check Python version
    print("\nPython Version:")
    print("="*60)
    python_version = sys.version_info
    print(f"Python {python_version.major}.{python_version.minor}.{python_version.micro}")

    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print(f"{WARN} WARNING: Python 3.8+ recommended")
    else:
        print(f"{CHECK} Python version OK")

    # Check core dependencies
    print("\nCore Dependencies:")
    print("="*60)

    core_packages = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('matplotlib', 'Matplotlib'),
        ('cv2', 'OpenCV'),
        ('sklearn', 'Scikit-learn'),
        ('PIL', 'Pillow')
    ]

    core_ok = True
    for package, display in core_packages:
        if not check_import(package, display):
            core_ok = False

    # Check TensorFlow/Keras
    print("\nDeep Learning Framework:")
    print("="*60)

    tf_ok = check_version('tensorflow', '2.13.0')

    if tf_ok:
        import tensorflow as tf
        print(f"\nGPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
        if len(tf.config.list_physical_devices('GPU')) > 0:
            print(f"{CHECK} GPU detected (training akan lebih cepat)")
        else:
            print(f"{WARN} No GPU detected (training akan menggunakan CPU)")

    # Check other dependencies
    print("\nOther Dependencies:")
    print("="*60)

    other_packages = [
        ('tqdm', 'TQDM'),
        ('seaborn', 'Seaborn'),
    ]

    for package, display in other_packages:
        check_import(package, display)

    # Check directories and files
    dirs_ok = check_directories()
    files_ok = check_files()

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    all_ok = core_ok and tf_ok and dirs_ok and files_ok

    if all_ok:
        print(f"{CHECK} All checks passed!")
        print("\nNext steps:")
        print("1. Run training notebook: jupyter notebook notebooks/train_model.ipynb")
        print("2. Or run inference: python src/inference.py --help")
        return 0
    else:
        print(f"{WARN} Some checks failed!")
        print("\nTo fix:")
        print("1. Install missing packages: pip install -r requirements.txt")
        print("2. Create missing directories manually")
        print("3. Re-run this script: python src/verify_setup.py")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
