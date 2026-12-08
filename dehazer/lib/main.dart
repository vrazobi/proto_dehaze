import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:gal/gal.dart';
import 'package:http/http.dart' as http;
import 'package:image_picker/image_picker.dart';

// Alamat server (laptop yang menjalankan server.py). Bisa diubah dari menu (☰) di app.
// - Wi-Fi sama : http://IP_LAPTOP:8000   (cek IP dengan `ipconfig`)
// - Kabel USB  : http://127.0.0.1:8000   (jalankan `adb reverse tcp:8000 tcp:8000`)
const defaultServerUrl = 'http://10.241.35.109:8000';

const appTitle = 'AI Image Dehazing';
const maxUploadMb = 10;

const bgColor = Color(0xFF0E1117);
const borderColor = Color(0x40788CA0); // rgba(120,140,160,.25)
const accent = Color(0xFFFF4B4B);

void main() => runApp(const DehazeApp());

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

// ---------------------------------------------------------------- model data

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

// ---------------------------------------------------------------------- page

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _urlCtrl = TextEditingController(text: defaultServerUrl);
  final _picker = ImagePicker();

  String _modelName = 'Style Dehaze';

  int _source = 0; // 0 = upload perangkat, 1 = Google Drive
  PickedImage? _input;
  String? _inputError;
  PickedImage? _reference;
  String? _refError;

  List<String> _driveNames = [];
  String? _driveSelected;
  bool _driveLoading = false;
  bool _driveLoaded = false;
  String? _driveError;

  bool _running = false;
  DehazeResult? _result;
  String? _runTitle;
  String? _runDetail;
  String? _runWarning;

  @override
  void initState() {
    super.initState();
    _checkServer(silent: true);
  }

  @override
  void dispose() {
    _urlCtrl.dispose();
    super.dispose();
  }

  // ------------------------------------------------------------------ helpers

  Uri _uri(String path, [Map<String, String>? query]) {
    var base = _urlCtrl.text.trim();
    if (!base.startsWith('http')) base = 'http://$base';
    return Uri.parse(base).replace(path: path, queryParameters: query);
  }

  void _snack(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(msg)));
  }

  Future<PickedImage> _prepare(Uint8List bytes, String name,
      {int minSide = 1}) async {
    if (bytes.length > maxUploadMb * 1024 * 1024) {
      throw 'Ukuran file melewati batas $maxUploadMb MB.';
    }
    int w, h;
    try {
      final codec = await ui.instantiateImageCodec(bytes);
      final frame = await codec.getNextFrame();
      w = frame.image.width;
      h = frame.image.height;
      frame.image.dispose();
    } catch (_) {
      throw 'File tidak dapat dibaca sebagai gambar yang valid.';
    }
    if (w < minSide || h < minSide) {
      throw 'Gambar terlalu kecil. Gunakan minimal $minSide × $minSide piksel.';
    }
    return PickedImage(bytes, name, w, h);
  }

  String _kb(int bytes) => (bytes / 1024).toStringAsFixed(1);

  // ------------------------------------------------------------------- server

  Future<void> _checkServer({bool silent = false}) async {
    try {
      final res =
          await http.get(_uri('/info')).timeout(const Duration(seconds: 8));
      final model = jsonDecode(res.body)['model'].toString();
      if (mounted) setState(() => _modelName = model);
      if (!silent) _snack('Terhubung ke server.');
    } catch (e) {
      if (!silent) _snack('Tidak bisa terhubung ke server: $e');
    }
  }

  // -------------------------------------------------------------------- input

  Future<void> _pick({required bool reference}) async {
    final x = await _picker.pickImage(source: ImageSource.gallery);
    if (x == null) return;
    final bytes = await x.readAsBytes();
    try {
      final p = await _prepare(bytes, x.name, minSide: reference ? 1 : 16);
      setState(() {
        if (reference) {
          _reference = p;
          _refError = null;
        } else {
          _input = p;
          _inputError = null;
        }
      });
    } on String catch (msg) {
      setState(() {
        if (reference) {
          _refError = msg;
          _reference = null;
        } else {
          _inputError = msg;
          _input = null;
        }
      });
    }
  }

  Future<void> _loadDrive() async {
    setState(() {
      _driveLoading = true;
      _driveError = null;
    });
    try {
      final res =
          await http.get(_uri('/drive')).timeout(const Duration(minutes: 3));
      if (res.statusCode != 200) throw 'HTTP ${res.statusCode}';
      final list = (jsonDecode(res.body) as List).cast<String>();
      setState(() {
        _driveNames = list;
        _driveLoaded = true;
      });
      if (list.isNotEmpty) await _selectDrive(list.first);
    } catch (e) {
      setState(() => _driveError = 'Gagal mengambil gambar dari Drive: $e');
    } finally {
      if (mounted) setState(() => _driveLoading = false);
    }
  }

  Future<void> _selectDrive(String name) async {
    setState(() {
      _driveSelected = name;
      _driveLoading = true;
    });
    try {
      final res = await http.get(_uri('/drive/file', {'name': name}));
      if (res.statusCode != 200) throw 'HTTP ${res.statusCode}';
      final p = await _prepare(res.bodyBytes, name, minSide: 16);
      setState(() {
        _input = p;
        _inputError = null;
      });
    } on String catch (msg) {
      setState(() => _inputError = msg);
    } catch (e) {
      setState(() => _driveError = 'Gagal mengambil gambar dari Drive: $e');
    } finally {
      if (mounted) setState(() => _driveLoading = false);
    }
  }

  // ---------------------------------------------------------------------- run

  Future<void> _run() async {
    final input = _input;
    if (input == null) {
      setState(() {
        _runWarning = 'Unggah gambar yang valid terlebih dahulu.';
        _runTitle = null;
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
      final req = http.MultipartRequest('POST', _uri('/dehaze'));
      req.files.add(http.MultipartFile.fromBytes('image', input.bytes,
          filename: input.name));
      final ref = _reference;
      if (ref != null) {
        req.files.add(http.MultipartFile.fromBytes('reference', ref.bytes,
            filename: ref.name));
      }
      final streamed = await req.send().timeout(const Duration(minutes: 5));
      final res = await http.Response.fromStream(streamed);
      sw.stop();

      if (res.statusCode != 200) {
        var detail = res.body;
        try {
          detail = jsonDecode(res.body)['detail'].toString();
        } catch (_) {}
        setState(() {
          _runTitle = res.statusCode == 502
              ? 'Model Style Dehaze gagal memproses gambar.'
              : 'Pemrosesan gagal.';
          _runDetail = detail;
        });
        return;
      }

      final out = await _prepare(res.bodyBytes, 'result.png');
      final h = res.headers;
      setState(() {
        _result = DehazeResult(
          bytes: res.bodyBytes,
          inputBytes: input.bytes,
          elapsed: sw.elapsedMilliseconds / 1000,
          width: int.tryParse(h['x-out-w'] ?? '') ?? out.width,
          height: int.tryParse(h['x-out-h'] ?? '') ?? out.height,
          inputSize: input.size,
          hadReference: ref != null,
          psnr: double.tryParse(h['x-psnr'] ?? ''),
          ssim: double.tryParse(h['x-ssim'] ?? ''),
          dimensionMismatch: h['x-metrics-warning'] != null,
        );
      });
    } catch (e) {
      setState(() {
        _runTitle = 'Pemrosesan gagal.';
        _runDetail = '${e.runtimeType}: $e';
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

  // ----------------------------------------------------------------------- UI

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(backgroundColor: Colors.transparent, elevation: 0),
      drawer: _buildDrawer(),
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
                  const Divider(height: 48),
                  const Text(
                    'Catatan: demo model eksternal memiliki fokus pada citra satelit. '
                    'Hasil untuk foto umum bisa bervariasi. Belum ada benchmark '
                    'SOTS/O-HAZE/NH-HAZE/Dense-HAZE yang dijalankan oleh aplikasi ini.',
                    style: TextStyle(fontSize: 12, color: Colors.white60),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDrawer() {
    return Drawer(
      backgroundColor: const Color(0xFF1A1C24),
      child: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            _h('Model Dehazing', size: 20),
            const SizedBox(height: 8),
            Text(_modelName),
            const SizedBox(height: 6),
            const Text(
              'Inference dilakukan menggunakan checkpoint lokal pada '
              'perangkat yang menjalankan aplikasi.',
              style: TextStyle(fontSize: 12, color: Colors.white60),
            ),
            const Divider(height: 36),
            _h('Privasi', size: 20),
            const SizedBox(height: 8),
            const Text(
              'Gambar diproses secara lokal oleh aplikasi. Pastikan deployment '
              'tidak meneruskan gambar ke layanan eksternal.',
            ),
            const Divider(height: 36),
            _h('Server', size: 20),
            const SizedBox(height: 8),
            TextField(
              controller: _urlCtrl,
              keyboardType: TextInputType.url,
              decoration: const InputDecoration(
                labelText: 'Alamat server',
                hintText: 'http://192.168.1.10:8000',
                border: OutlineInputBorder(),
              ),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: () => _checkServer(),
              icon: const Icon(Icons.wifi_tethering),
              label: const Text('Tes koneksi'),
            ),
          ],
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
      child: const Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'PUSAT AI ITB · PROTOTYPE',
            style: TextStyle(
                fontSize: 13, letterSpacing: 1.1, color: Colors.white60),
          ),
          SizedBox(height: 6),
          Text('AI Image Dehazer',
              style: TextStyle(fontSize: 32, fontWeight: FontWeight.w700)),
          SizedBox(height: 4),
          Text('Reduce Haziness in An Image.',
              style: TextStyle(color: Colors.white70)),
        ],
      ),
    );
  }

  Widget _h(String text, {double size = 22}) => Text(text,
      style: TextStyle(fontSize: size, fontWeight: FontWeight.w600));

  // ----------------------------------------------------------- left: input

  Widget _leftPanel() {
    final input = _input;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        _h('1 · Input gambar'),
        const SizedBox(height: 12),
        SizedBox(
          width: double.infinity,
          child: SegmentedButton<int>(
            segments: const [
              ButtonSegment(value: 0, label: Text('Upload perangkat')),
              ButtonSegment(value: 1, label: Text('Google Drive')),
            ],
            selected: {_source},
            onSelectionChanged: (s) {
              setState(() => _source = s.first);
              if (_source == 1 && !_driveLoaded && !_driveLoading) {
                _loadDrive();
              }
            },
          ),
        ),
        const SizedBox(height: 12),
        if (_source == 0)
          OutlinedButton.icon(
            onPressed: () => _pick(reference: false),
            icon: const Icon(Icons.upload_file),
            label: const Text('Pilih gambar (maks. 10 MB)'),
          )
        else
          _drivePicker(),
        const SizedBox(height: 12),
        if (_inputError != null) _Notice(_inputError!, kind: 'error'),
        if (input != null) ...[
          ClipRRect(
            borderRadius: BorderRadius.circular(8),
            child: Image.memory(input.bytes, fit: BoxFit.contain),
          ),
          const SizedBox(height: 6),
          const Text('Gambar input',
              style: TextStyle(fontSize: 12, color: Colors.white60)),
          Text('${input.width} × ${input.height} px · ${_kb(input.size)} KB',
              style: const TextStyle(fontSize: 12, color: Colors.white60)),
        ] else if (_inputError == null)
          const _Notice('Unggah gambar untuk memulai.'),
        const SizedBox(height: 20),
        const Text(
          'Ground-truth/reference (opsional; wajib pasangan yang benar-benar cocok)',
        ),
        const SizedBox(height: 4),
        const Text(
          'Metrik hanya dihitung untuk reference yang valid dan sejajar dimensinya.',
          style: TextStyle(fontSize: 12, color: Colors.white60),
        ),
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
            child: const Text('Jalankan dehazing'),
          ),
        ),
      ],
    );
  }

  Widget _drivePicker() {
    if (_driveLoading && _driveNames.isEmpty) {
      return const Padding(
        padding: EdgeInsets.symmetric(vertical: 8),
        child: Row(children: [
          SizedBox(
              width: 18,
              height: 18,
              child: CircularProgressIndicator(strokeWidth: 2)),
          SizedBox(width: 12),
          Text('Mengambil daftar gambar dari Drive...'),
        ]),
      );
    }
    if (_driveError != null) {
      return Column(children: [
        _Notice(_driveError!, kind: 'error'),
        const SizedBox(height: 8),
        OutlinedButton(onPressed: _loadDrive, child: const Text('Coba lagi')),
      ]);
    }
    if (_driveLoaded && _driveNames.isEmpty) {
      return const _Notice(
        'Gambar tidak ditemukan. Pastikan folder Drive bisa diakses dan berisi gambar.',
        kind: 'warning',
      );
    }
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12),
      decoration: BoxDecoration(
        border: Border.all(color: borderColor),
        borderRadius: BorderRadius.circular(8),
      ),
      child: DropdownButton<String>(
        isExpanded: true,
        underline: const SizedBox.shrink(),
        hint: const Text('Pilih gambar dari Drive'),
        value: _driveSelected,
        items: _driveNames
            .map((n) => DropdownMenuItem(
                value: n, child: Text(n, overflow: TextOverflow.ellipsis)))
            .toList(),
        onChanged: (v) {
          if (v != null) _selectDrive(v);
        },
      ),
    );
  }

  // ---------------------------------------------------------- right: hasil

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
              Expanded(
                  child: Text('Memproses gambar dengan model Style Dehaze...')),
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
          const _Notice(
              'Hasil akan muncul setelah API model berhasil memproses gambar.'),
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
          Expanded(child: _labeled(r.bytes, 'After · hasil API model')),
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
      const SizedBox(height: 8),
      const Text(
        'Waktu yang ditampilkan mencakup pengiriman gambar, antrean/komputasi '
        'server, dan pengambilan hasil—bukan murni waktu inferensi GPU.',
        style: TextStyle(fontSize: 12, color: Colors.white60),
      ),
      const SizedBox(height: 12),
      if (r.psnr != null && r.ssim != null)
        _metricRow([
          _Metric('PSNR', '${r.psnr!.toStringAsFixed(2)} dB'),
          _Metric('SSIM', r.ssim!.toStringAsFixed(4)),
        ])
      else if (r.hadReference && r.dimensionMismatch)
        const _Notice(
          'PSNR/SSIM tidak dihitung karena dimensi reference berbeda dari output.',
          kind: 'warning',
        )
      else if (!r.hadReference)
        const Text(
          'PSNR/SSIM tidak ditampilkan karena ground-truth/reference belum diberikan.',
          style: TextStyle(fontSize: 12, color: Colors.white60),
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

// ------------------------------------------------------------------- widgets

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
  final String kind; // info | warning | error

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