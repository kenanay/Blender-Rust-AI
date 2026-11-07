# Kinematik: Serbest Düşüş ve Hareket Denklemleri

## Amaç

Sabit ivme altında (yerçekimi) bir nesnenin konumunu ve hızını zaman fonksiyonu olarak hesaplamak.

## Matematik Alanı

Klasik mekanik, kinematik, diferansiyel ve integral hesap

## Semboller ve Birimler

| Sembol | Açıklama | Birim | Tip |
|--------|----------|-------|-----|
| $\mathbf{x}(t)$ | Konum vektörü | m (metre) | $\mathbb{R}^3$ |
| $\mathbf{v}(t)$ | Hız vektörü | m/s | $\mathbb{R}^3$ |
| $\mathbf{a}(t)$ | İvme vektörü | m/s² | $\mathbb{R}^3$ |
| $\mathbf{g}$ | Yerçekimi ivmesi | m/s² | $\mathbb{R}^3$ |
| $t$ | Zaman | s (saniye) | $\mathbb{R}_{\geq 0}$ |
| $\mathbf{x}_0$ | Başlangıç konumu | m | $\mathbb{R}^3$ |
| $\mathbf{v}_0$ | Başlangıç hızı | m/s | $\mathbb{R}^3$ |

## Formüller

### Sabit İvme Altında Konum

$$
\mathbf{x}(t) = \mathbf{x}_0 + \mathbf{v}_0 t + \frac{1}{2} \mathbf{a} t^2
$$

Yerçekimi durumunda ($\mathbf{a} = \mathbf{g}$):

$$
\mathbf{x}(t) = \mathbf{x}_0 + \mathbf{v}_0 t + \frac{1}{2} \mathbf{g} t^2
$$

### Sabit İvme Altında Hız

$$
\mathbf{v}(t) = \mathbf{v}_0 + \mathbf{a} t
$$

Yerçekimi durumunda:

$$
\mathbf{v}(t) = \mathbf{v}_0 + \mathbf{g} t
$$

### Bileşenler Halinde (Z-UP Koordinat Sistemi)

Z ekseni yukarı yönlü, yerçekimi aşağı doğru: $\mathbf{g} = (0, 0, -9.81)$ m/s²

**X bileşeni:**
$$
x(t) = x_0 + v_{0x} t
$$

**Y bileşeni:**
$$
y(t) = y_0 + v_{0y} t
$$

**Z bileşeni:**
$$
z(t) = z_0 + v_{0z} t - \frac{1}{2} g t^2 \quad \text{(g = 9.81 m/s²)}
$$

## Algoritma Adımları

### Analitik Hesaplama (Blender Smoke Test)

**Girdi:**
- Başlangıç konumu: $\mathbf{x}_0 = (x_0, y_0, z_0)$
- Başlangıç hızı: $\mathbf{v}_0 = (v_{0x}, v_{0y}, v_{0z})$
- Yerçekimi: $\mathbf{g} = (0, 0, -9.81)$ m/s²
- Zaman: $t$ saniye

**İşlem:**
1. Her bileşen için konum hesapla:
   - $x = x_0 + v_{0x} \cdot t + 0.5 \cdot g_x \cdot t^2$
   - $y = y_0 + v_{0y} \cdot t + 0.5 \cdot g_y \cdot t^2$
   - $z = z_0 + v_{0z} \cdot t + 0.5 \cdot g_z \cdot t^2$

2. Her bileşen için hız hesapla:
   - $v_x = v_{0x} + g_x \cdot t$
   - $v_y = v_{0y} + g_y \cdot t$
   - $v_z = v_{0z} + g_z \cdot t$

**Çıktı:**
- Konum: $\mathbf{x}(t) = (x, y, z)$
- Hız: $\mathbf{v}(t) = (v_x, v_y, v_z)$

### Zaman Ayrıklaştırma

Frame bazlı simülasyon için:

**Parametreler:**
- Frame rate: $f = 60$ FPS
- Zaman adımı: $\Delta t = \frac{1}{f} = 0.0166667$ s

**Frame $n$ için zaman:**
$$
t_n = n \cdot \Delta t
$$

## Rust/Python Fonksiyonları

### Python (Blender)

```python
def calculate_trajectory(p0, v0, g, t):
    """
    Args:
        p0: [x0, y0, z0] - Başlangıç konumu
        v0: [vx0, vy0, vz0] - Başlangıç hızı
        g: [gx, gy, gz] - Yerçekimi
        t: float - Zaman (saniye)
    
    Returns:
        (position, velocity) tuple
    """
    position = [
        p0[i] + v0[i] * t + 0.5 * g[i] * t * t
        for i in range(3)
    ]
    
    velocity = [
        v0[i] + g[i] * t
        for i in range(3)
    ]
    
    return position, velocity
```

### Rust (İleride Physics Engine)

```rust
pub fn calculate_trajectory(
    p0: [f64; 3],
    v0: [f64; 3],
    g: [f64; 3],
    t: f64,
) -> ([f64; 3], [f64; 3]) {
    let position = [
        p0[0] + v0[0] * t + 0.5 * g[0] * t * t,
        p0[1] + v0[1] * t + 0.5 * g[1] * t * t,
        p0[2] + v0[2] * t + 0.5 * g[2] * t * t,
    ];
    
    let velocity = [
        v0[0] + g[0] * t,
        v0[1] + g[1] * t,
        v0[2] + g[2] * t,
    ];
    
    (position, velocity)
}
```

## Varsayımlar

1. **Sabit İvme**: Yerçekimi tüm simülasyon boyunca sabit ($\mathbf{g} = (0, 0, -9.81)$ m/s²)
2. **Hava Sürtünmesi Yok**: Serbest düşüş, sürtünme kuvveti ihmal edilir
3. **Nokta Kütle**: Nesne bir nokta olarak modellenmiştir, dönme yok
4. **Çarpışma Yok**: İlk smoke test'te zemin veya engel yok
5. **Düzlemsel Yerçekimi**: Yerçekimi vektörü değişmez

## Zaman ve Bellek Karmaşıklığı

### Analitik Hesaplama
- **Zaman**: $O(1)$ - Sabit sayıda işlem (9 çarpma, 6 toplama)
- **Bellek**: $O(1)$ - Yalnızca vektörler (her biri 3 × f64 = 24 byte)

### Frame Bazlı Hesaplama (N frame)
- **Zaman**: $O(N)$ - Her frame bağımsız hesaplanır
- **Bellek**: $O(N)$ - Tüm frame'leri saklamak için (JSONL'de)

## Avantaj ve Dezavantajlar

### Analitik Çözüm

**Avantajlar:**
- ✅ Kesin sonuç (nümerik hata yok)
- ✅ Hızlı hesaplama
- ✅ Herhangi bir $t$ için direkt erişim
- ✅ Test ve doğrulama için ideal referans

**Dezavantajlar:**
- ❌ Sadece basit sistemler için geçerli (sabit ivme)
- ❌ Çarpışma, değişken kuvvetler ile genelleşmez
- ❌ Gerçek fizik simülasyonlarına tam eşdeğer değil

### Nümerik Entegrasyon (İleride)

**Avantajlar:**
- ✅ Karmaşık sistemler için genel
- ✅ Çarpışma, sürtünme, değişken kuvvetler
- ✅ Gerçek fizik motorlarıyla uyumlu (Blender Rigid Body)

**Dezavantajlar:**
- ❌ Nümerik hata birikimi
- ❌ Zaman adımına bağımlı hassasiyet
- ❌ Analitik çözüm kadar hızlı değil

## Alternatifler

### 1. Euler Entegrasyonu
$$
\mathbf{x}_{n+1} = \mathbf{x}_n + \mathbf{v}_n \Delta t
$$
$$
\mathbf{v}_{n+1} = \mathbf{v}_n + \mathbf{a}_n \Delta t
$$

**Neden Kullanmadık**: Smoke test için analitik çözüm yeterli ve kesin.

### 2. Verlet Entegrasyonu
$$
\mathbf{x}_{n+1} = 2\mathbf{x}_n - \mathbf{x}_{n-1} + \mathbf{a}_n \Delta t^2
$$

**Neden Kullanmadık**: Daha karmaşık, sabit ivme için gereksiz.

### 3. Runge-Kutta (RK4)
Daha yüksek mertebeden nümerik entegrasyon.

**Neden Kullanmadık**: Analitik çözüm mevcut, nümerik yöntem gereksiz.

## Test Örneği

### Girdi
```json
{
  "p0": [0.0, 0.0, 2.0],
  "v0": [0.0, 0.0, 0.0],
  "g": [0.0, 0.0, -9.81],
  "t": 1.0
}
```

### Beklenen Çıktı
```json
{
  "position": [0.0, 0.0, -2.905],
  "velocity": [0.0, 0.0, -9.81]
}
```

### Hesaplama
$$
z(1) = 2.0 + 0.0 \cdot 1 + 0.5 \cdot (-9.81) \cdot 1^2 = 2.0 - 4.905 = -2.905 \text{ m}
$$

$$
v_z(1) = 0.0 + (-9.81) \cdot 1 = -9.81 \text{ m/s}
$$

**Not**: $z < 0$ → Nesne zeminin altına geçmiş (çarpışma yok, smoke test)

## Kaynaklar

- [Kinematic Equations - Khan Academy](https://www.khanacademy.org/science/physics/one-dimensional-motion/kinematic-formulas)
- [Classical Mechanics - Goldstein](https://en.wikipedia.org/wiki/Classical_Mechanics_(Goldstein_book))
- Blender Physics Documentation

## ADR Bağlantısı

- [ADR-0001: Rust Workspace Architecture](../adr/0001-rust-workspace-architecture.md)

---

**Son Güncelleme**: 2026-11-07  
**Kullanıldığı Modül**: `blender/generate_smoke.py`  
**Test Durumu**: ✅ 1200 kayıt doğrulandı (smoke test)
