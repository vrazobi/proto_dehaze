import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:gal/gal.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:onnxruntime/onnxruntime.dart';

const appTitle = 'AI Image Dehazing';
const maxUploadMb = 10;
const modelInputSize = 512; // sesuai ukuran export ONNX

const bgColor = Color(0xFF0E1117);
const borderColor = Color(0x40788CA0);
const accent = Color(0xFFFF4B4B);

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const DehazeApp());
}

class DehazeApp extends StatelessWidget {
  const DehazeApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: appTitle,
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        useMaterial3: true,
        scaffoldBackgroundColor: bgColor,
        colorScheme: const ColorScheme.dark(primary: accent, surface: bgColor),
      ),
      home: const HomePage(),
    );
  }
}

class PickedImage {
  PickedImage(this.bytes, this.name, this.width, this.height);
  final Uint8List bytes;
  final String name;
  final int width;
  final int height;
  int get size => bytes.length;
}

class DehazeResult {
  DehazeResult({
    required this.bytes,
    required this.inputBytes,
    required this.elapsed,
    required this.width,
    required this.height,
    required this.inputSize,
    required this.hadReference,
    this.psnr,
    this.ssim,
    this.dimensionMismatch = false,
  });
  final Uint8List bytes;
  final Uint8List inputBytes;
  final double elapsed;
  final int width;
  final int height;
  final int inputSize;
  final bool hadReference;
  final double? psnr;
  final double? ssim;
  final bool dimensionMismatch;
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _picker = ImagePicker();
  OrtSession? _session;
  bool _modelReady = false;
  String? _modelError;

  PickedImage? _input;
  String? _inputError;
  PickedImage? _reference;
  String? _refError;

  bool _running = false;
  DehazeResult? _result;
  String? _runTitle;
  String? _runDetail;
  String? _runWarning;

  @override
  void initState() {
    super.initState();
    _initModel();
  }

  @override
  void dispose() {
    _session?.release();
    OrtEnv.instance.release();
    super.dispose();
  }

  Future<void> _initModel() async {
    try {
      OrtEnv.instance.init();
      final sessionOptions = OrtSessionOptions();
      final rawAssetFile = await rootBundle.load('lib/asset/aodnet.onnx');
      final bytes = rawAssetFile.buffer.asUint8List();
      _session = OrtSession.fromBuffer(bytes, sessionOptions);
      if (mounted) setState(() => _modelReady = true);
    } catch (e) {
      if (mounted) setState(() => _modelError = 'Gagal memuat model lokal: $e');
    }
  }

  void _snack(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(msg)));
  }

  String _kb(int bytes) => (bytes / 1024).toStringAsFixed(1);

  Future<void> _pick({required bool reference}) async {
    final x = await _picker.pickImage(source: ImageSource.gallery);
    if (x == null) return;
    final bytes = await x.readAsBytes();

    if (bytes.length > maxUploadMb * 1024 * 1024) {
      setState(() {
        if (reference) {
          _refError = 'Ukuran file melewati batas $maxUploadMb MB.';
          _reference = null;
        } else {
          _inputError = 'Ukuran file melewati batas $maxUploadMb MB.';
          _input = null;
        }
      });
      return;
    }

    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      setState(() {
        if (reference) {
          _refError = 'File tidak dapat dibaca sebagai gambar.';
          _reference = null;
        } else {
          _inputError = 'File tidak dapat dibaca sebagai gambar.';
          _input = null;
        }
      });
      return;
    }

    final p = PickedImage(bytes, x.name, decoded.width, decoded.height);
    setState(() {
      if (reference) {
        _reference = p;
        _refError = null;
      } else {
        _input = p;
        _inputError = null;
      }
    });
  }

  // Konversi gambar ke Float32List [1, 3, H, W] (NCHW, nilai 0..1)
  Float32List _imageToTensor(img.Image image) {
    final floatList = Float32List(1 * 3 * image.height * image.width);
    final planeSize = image.height * image.width;
    for (int y = 0; y < image.height; y++) {
      for (int x = 0; x < image.width; x++) {
        final pixel = image.getPixel(x, y);
        final idx = y * image.width + x;
        floatList[idx] = pixel.r / 255.0; // R
        floatList[planeSize + idx] = pixel.g / 255.0; // G
        floatList[2 * planeSize + idx] = pixel.b / 255.0; // B
      }
    }
    return floatList;
  }

  // Konversi output tensor [1, 3, H, W] kembali ke img.Image
  img.Image _tensorToImage(List<double> data, int w, int h) {
    final out = img.Image(width: w, height: h);
    final planeSize = w * h;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final idx = y * w + x;
        final r = (data[idx].clamp(0.0, 1.0) * 255).round();
        final g = (data[planeSize + idx].clamp(0.0, 1.0) * 255).round();
        final b = (data[2 * planeSize + idx].clamp(0.0, 1.0) * 255).round();
        out.setPixelRgb(x, y, r, g, b);
      }
    }
    return out;
  }

  double _calcPsnr(img.Image a, img.Image b) {
    double mse = 0;
    final n = a.width * a.height * 3;
    for (int y = 0; y < a.height; y++) {
      for (int x = 0; x < a.width; x++) {
        final pa = a.getPixel(x, y);
        final pb = b.getPixel(x, y);
        mse += math.pow(pa.r - pb.r, 2) +
            math.pow(pa.g - pb.g, 2) +
            math.pow(pa.b - pb.b, 2);
      }
    }
    mse /= n;
    if (mse == 0) return 100.0;
    return 10 * (math.log(255 * 255 / mse) / math.ln10);
  }

  Future<void> _run() async {
    final input = _input;
    final session = _session;
    if (input == null) {
      setState(() => _runWarning = 'Unggah gambar yang valid terlebih dahulu.');
      return;
    }
    if (session == null || !_modelReady) {
      setState(() {
        _runTitle = 'Model belum siap.';
        _runDetail = _modelError ?? 'Sedang memuat model lokal...';
      });
      return;
    }

    setState(() {
      _running = true;
      _result = null;
      _runTitle = null;
      _runDetail = null;
      _runWarning = null;
    });

    final sw = Stopwatch()..start();
    try {
      final decoded = img.decodeImage(input.bytes)!;
      final resized = img.copyResize(
        decoded,
        width: modelInputSize,
        height: modelInputSize,
      );

      final tensorData = _imageToTensor(resized);
      final inputOrt = OrtValueTensor.createTensorWithDataList(
        tensorData,
        [1, 3, modelInputSize, modelInputSize],
      );
      final runOptions = OrtRunOptions();
      final outputs = session.run(runOptions, {'input': inputOrt});
      inputOrt.release();
      runOptions.release();

      final rawOut = (outputs.first?.value as List)
          .expand((c) => c as List)
          .expand((r) => r as List)
          .expand((v) => v as List)
          .map((e) => (e as num).toDouble())
          .toList();

      for (final o in outputs) {
        o?.release();
      }

      final outResized = _tensorToImage(rawOut, modelInputSize, modelInputSize);
      final finalImg = img.copyResize(
        outResized,
        width: decoded.width,
        height: decoded.height,
      );
      final outBytes = Uint8List.fromList(img.encodePng(finalImg));
      sw.stop();

      double? psnrVal;
      bool mismatch = false;
      if (_reference != null) {
        final refImg = img.decodeImage(_reference!.bytes);
        if (refImg != null &&
            refImg.width == finalImg.width &&
            refImg.height == finalImg.height) {
          psnrVal = _calcPsnr(finalImg, refImg);
        } else {
          mismatch = true;
        }
      }

      setState(() {
        _result = DehazeResult(
          bytes: outBytes,
          inputBytes: input.bytes,
          elapsed: sw.elapsedMilliseconds / 1000,
          width: finalImg.width,
          height: finalImg.height,
          inputSize: input.size,
          hadReference: _reference != null,
          psnr: psnrVal,
          ssim: null,
          dimensionMismatch: mismatch,
        );
      });
    } catch (e) {
      setState(() {
        _runTitle = 'Pemrosesan lokal gagal.';
        _runDetail = e.toString();
      });
    } finally {
      if (mounted) setState(() => _running = false);
    }
  }

  Future<void> _save() async {
    final r = _result;
    if (r == null) return;
    try {
      await Gal.putImageBytes(r.bytes, album: 'Dehazed');
      _snack('Hasil disimpan ke galeri (album Dehazed).');
    } catch (e) {
      _snack('Gagal menyimpan: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(backgroundColor: Colors.transparent, elevation: 0),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 48),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 1180),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  _hero(),
                  const SizedBox(height: 20),
                  LayoutBuilder(builder: (context, c) {
                    if (c.maxWidth >= 900) {
                      return Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Expanded(flex: 21, child: _leftPanel()),
                          const SizedBox(width: 32),
                          Expanded(flex: 20, child: _rightPanel()),
                        ],
                      );
                    }
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        _leftPanel(),
                        const SizedBox(height: 28),
                        _rightPanel(),
                      ],
                    );
                  }),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _hero() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 22),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.centerLeft,
          end: Alignment.centerRight,
          colors: [Color(0x2E284B78), Color(0x1A5A96AA)],
        ),
        border: Border.all(color: borderColor),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            _modelReady ? 'OFFLINE · ON-DEVICE READY' : 'MEMUAT MODEL LOKAL...',
            style: const TextStyle(
                fontSize: 13, letterSpacing: 1.1, color: Colors.white60),
          ),
          const SizedBox(height: 6),
          const Text('AI Image Dehazer',
              style: TextStyle(fontSize: 32, fontWeight: FontWeight.w700)),
          const SizedBox(height: 4),
          const Text('Standalone · Tanpa Server.',
              style: TextStyle(color: Colors.white70)),
        ],
      ),
    );
  }

  Widget _h(String text, {double size = 22}) => Text(text,
      style: TextStyle(fontSize: size, fontWeight: FontWeight.w600));

  Widget _leftPanel() {
    final input = _input;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _h('1 · Input gambar'),
        const SizedBox(height: 12),
        OutlinedButton.icon(
          onPressed: () => _pick(reference: false),
          icon: const Icon(Icons.upload_file),
          label: const Text('Pilih gambar (maks. 10 MB)'),
        ),
        const SizedBox(height: 12),
        if (_inputError != null) _Notice(_inputError!, kind: 'error'),
        if (input != null) ...[
          ClipRRect(
            borderRadius: BorderRadius.circular(8),
            child: Image.memory(input.bytes, fit: BoxFit.contain),
          ),
          const SizedBox(height: 6),
          Text('${input.width} × ${input.height} px · ${_kb(input.size)} KB',
              style: const TextStyle(fontSize: 12, color: Colors.white60)),
        ] else if (_inputError == null)
          const _Notice('Unggah gambar untuk memulai.'),
        const SizedBox(height: 20),
        const Text('Ground-truth/reference (opsional untuk PSNR)'),
        const SizedBox(height: 8),
        Row(
          children: [
            OutlinedButton.icon(
              onPressed: () => _pick(reference: true),
              icon: const Icon(Icons.image_outlined),
              label: const Text('Pilih reference'),
            ),
            if (_reference != null) ...[
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  '${_reference!.name}\n${_reference!.width} × ${_reference!.height} px',
                  style: const TextStyle(fontSize: 12, color: Colors.white60),
                  overflow: TextOverflow.ellipsis,
                  maxLines: 2,
                ),
              ),
              IconButton(
                onPressed: () => setState(() => _reference = null),
                icon: const Icon(Icons.close),
              ),
            ],
          ],
        ),
        if (_refError != null) ...[
          const SizedBox(height: 8),
          _Notice(_refError!, kind: 'error'),
        ],
        const SizedBox(height: 20),
        SizedBox(
          width: double.infinity,
          height: 46,
          child: FilledButton(
            style: FilledButton.styleFrom(
              backgroundColor: accent,
              foregroundColor: Colors.white,
              shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12)),
            ),
            onPressed: _running ? null : _run,
            child: const Text('Jalankan dehazing (Lokal)'),
          ),
        ),
      ],
    );
  }

  Widget _rightPanel() {
    final r = _result;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _h('2 · Hasil dehazing'),
        const SizedBox(height: 12),
        if (_running)
          const Padding(
            padding: EdgeInsets.symmetric(vertical: 8),
            child: Row(children: [
              SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(strokeWidth: 2)),
              SizedBox(width: 12),
              Expanded(child: Text('Memproses gambar di perangkat...')),
            ]),
          ),
        if (_runWarning != null) _Notice(_runWarning!, kind: 'warning'),
        if (_runTitle != null) ...[
          _Notice(_runTitle!, kind: 'error'),
          if (_runDetail != null)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: Text('Detail: $_runDetail',
                  style: const TextStyle(fontSize: 12, color: Colors.white60)),
            ),
        ],
        if (r != null)
          ..._resultWidgets(r)
        else if (!_running && _runTitle == null && _runWarning == null)
          const _Notice('Hasil akan muncul setelah model lokal selesai memproses.'),
      ],
    );
  }

  List<Widget> _resultWidgets(DehazeResult r) {
    return [
      Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Expanded(child: _labeled(r.inputBytes, 'Before')),
          const SizedBox(width: 8),
          Expanded(child: _labeled(r.bytes, 'After · hasil lokal')),
        ],
      ),
      const SizedBox(height: 12),
      SizedBox(
        width: double.infinity,
        height: 46,
        child: OutlinedButton.icon(
          style: OutlinedButton.styleFrom(
            shape:
                RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
          ),
          onPressed: _save,
          icon: const Icon(Icons.download),
          label: const Text('Download hasil (PNG)'),
        ),
      ),
      const SizedBox(height: 12),
      _metricRow([
        _Metric('Waktu proses', '${r.elapsed.toStringAsFixed(2)} s'),
        _Metric('Dimensi output', '${r.width} × ${r.height} px'),
        _Metric('Ukuran input', '${_kb(r.inputSize)} KB'),
      ]),
      const SizedBox(height: 12),
      if (r.psnr != null)
        _metricRow([
          _Metric('PSNR', '${r.psnr!.toStringAsFixed(2)} dB'),
        ])
      else if (r.hadReference && r.dimensionMismatch)
        const _Notice(
          'PSNR tidak dihitung karena dimensi reference berbeda dari output.',
          kind: 'warning',
        ),
    ];
  }

  Widget _labeled(Uint8List bytes, String caption) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        ClipRRect(
          borderRadius: BorderRadius.circular(8),
          child: Image.memory(bytes, fit: BoxFit.contain),
        ),
        const SizedBox(height: 4),
        Text(caption,
            style: const TextStyle(fontSize: 12, color: Colors.white60)),
      ],
    );
  }

  Widget _metricRow(List<Widget> items) {
    final children = <Widget>[];
    for (var i = 0; i < items.length; i++) {
      if (i > 0) children.add(const SizedBox(width: 8));
      children.add(Expanded(child: items[i]));
    }
    return Row(crossAxisAlignment: CrossAxisAlignment.start, children: children);
  }
}

class _Metric extends StatelessWidget {
  const _Metric(this.label, this.value);
  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      decoration: BoxDecoration(
        border: Border.all(color: borderColor),
        borderRadius: BorderRadius.circular(14),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(label,
              style: const TextStyle(fontSize: 12, color: Colors.white60)),
          const SizedBox(height: 2),
          Text(value,
              style:
                  const TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
        ],
      ),
    );
  }
}

class _Notice extends StatelessWidget {
  const _Notice(this.text, {this.kind = 'info'});
  final String text;
  final String kind;

  @override
  Widget build(BuildContext context) {
    final Color bg, fg;
    final IconData icon;
    switch (kind) {
      case 'warning':
        bg = const Color(0x26FFC107);
        fg = const Color(0xFFFFE08A);
        icon = Icons.warning_amber_rounded;
      case 'error':
        bg = const Color(0x26FF2B2B);
        fg = const Color(0xFFFFABAB);
        icon = Icons.error_outline;
      default:
        bg = const Color(0x261C83E1);
        fg = const Color(0xFFA6D4FF);
        icon = Icons.info_outline;
    }
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.only(bottom: 4),
      padding: const EdgeInsets.all(14),
      decoration:
          BoxDecoration(color: bg, borderRadius: BorderRadius.circular(8)),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, color: fg, size: 20),
          const SizedBox(width: 10),
          Expanded(child: Text(text, style: TextStyle(color: fg))),
        ],
      ),
    );
  }
}