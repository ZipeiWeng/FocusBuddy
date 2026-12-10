#pragma once
#include <Arduino.h>
#include <SPI.h>
#include <stdint.h>
#include <stddef.h>

// ESP32-S3 / Arduino-ESP32 3.3.12, two identically initialized GC9A01A panels.
// Shared SCK=12 and MOSI=11; separate CS=10/4 and DC=13/5 need no rewiring.
// Initialize both Adafruit display objects separately, with rotation 0 and
// RGB565, before begin(). This class writes the SAME packed image to both.
// It intentionally does not reset either panel or call SPI.begin().
//
// Write-only broadcasting is possible because both selected panels receive
// the same command and data bits. Never use this path for panel reads. Both
// DC pins are changed while SCK is idle, before the next blocking SPI write.
// Use one application task to own all display writes; do not nest Adafruit
// startWrite()/endWrite() around this class or call it from an ISR.
namespace FocusBuddyEyes {

class BroadcastDisplay {
 public:
  explicit BroadcastDisplay(SPIClass &spi, uint32_t hz = 40000000,
                            uint8_t leftCS = 10, uint8_t leftDC = 13,
                            uint8_t rightCS = 4, uint8_t rightDC = 5)
      : spi_(spi), hz_(hz), leftCS_(leftCS), leftDC_(leftDC),
        rightCS_(rightCS), rightDC_(rightDC) {}

  // Call after SPI.begin(12,-1,11,-1), both screen.begin(hz), and rotation 0.
  // A 12 MHz fallback may be passed if that is the known stable wiring speed.
  // Reject rather than silently raise an invalid/requested-over-40MHz speed.
  bool begin() {
    if (hz_ == 0 || hz_ > 40000000 || !spi_.bus()) return false;
    pinMode(leftCS_, OUTPUT); pinMode(rightCS_, OUTPUT);
    digitalWrite(leftCS_, HIGH); digitalWrite(rightCS_, HIGH);
    pinMode(leftDC_, OUTPUT); pinMode(rightDC_, OUTPUT);
    setDataMode(HIGH);
    spi_.setHwCs(false); // manual CS only; no third automatically driven CS
    ready_ = true;
    return true;
  }

  // Coordinates are unrotated panel pixels. 'pixels' is a tightly packed
  // native uint16_t RGB565 rectangle (no row padding), NOT byte-swapped data.
  // pixelCount is the available buffer length in PIXELS, for bounds checking.
  // Returns validation success, not hardware acknowledgement (SPI is write-only).
  bool writeRect(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                 const uint16_t *pixels, size_t pixelCount) {
    if (w == 0 || h == 0) return true;
    const uint32_t required = uint32_t(w) * uint32_t(h);
    if (!ready_ || !pixels || x >= 240 || y >= 240 ||
        uint32_t(x) + w > 240 || uint32_t(y) + h > 240 ||
        pixelCount < required) return false;

    // Configure the bus before selecting either panel. There are no clocks
    // between selecting the first panel and selecting the second panel.
    spi_.beginTransaction(SPISettings(hz_, MSBFIRST, SPI_MODE0));
    digitalWrite(leftCS_, LOW); digitalWrite(rightCS_, LOW);

    // Explicit high-byte-first address bytes avoid CPU endianness ambiguity.
    // Four-byte alignment also suits the ESP32 core's 32-bit FIFO reads.
    alignas(4) uint8_t address[4];
    const uint16_t x2 = uint16_t(x + w - 1), y2 = uint16_t(y + h - 1);
    command(0x2A); // CASET
    address[0] = uint8_t(x >> 8); address[1] = uint8_t(x);
    address[2] = uint8_t(x2 >> 8); address[3] = uint8_t(x2);
    spi_.writeBytes(address, 4);
    command(0x2B); // RASET / PASET
    address[0] = uint8_t(y >> 8); address[1] = uint8_t(y);
    address[2] = uint8_t(y2 >> 8); address[3] = uint8_t(y2);
    spi_.writeBytes(address, 4);
    command(0x2C); // RAMWR; command() leaves both DC pins HIGH

    writeNativePixels(pixels, required);
    // Arduino-ESP32 writePixels()/write() are blocking FIFO transfers here.
    // Both panels are released only after the last data bit has completed.
    digitalWrite(leftCS_, HIGH); digitalWrite(rightCS_, HIGH);
    spi_.endTransaction();
    return true;
  }

  bool writeFrame(const uint16_t *pixels, size_t pixelCount) {
    return writeRect(0, 0, 240, 240, pixels, pixelCount);
  }

 private:
  SPIClass &spi_;
  uint32_t hz_;
  uint8_t leftCS_, leftDC_, rightCS_, rightDC_;
  bool ready_ = false;

  void setDataMode(uint8_t level) {
    digitalWrite(leftDC_, level);
    digitalWrite(rightDC_, level);
  }

  void command(uint8_t value) {
    setDataMode(LOW);
    spi_.write(value);
    setDataMode(HIGH);
  }

  void writeOnePixel(uint16_t color) {
    spi_.write(uint8_t(color >> 8));
    spi_.write(uint8_t(color));
  }

  void writeNativePixels(const uint16_t *pixels, uint32_t count) {
    // The 3.3.12 HAL casts the source to uint32_t* and rounds a transfer up to
    // whole words. Align the main transfer and handle a trailing single pixel
    // separately, avoiding an out-of-buffer 32-bit read of a 2-byte tail.
    if (count && (reinterpret_cast<uintptr_t>(pixels) & 3u)) {
      writeOnePixel(*pixels++);
      --count;
    }
    const uint32_t evenCount = count & ~uint32_t(1);
    if (evenCount) {
      // ESP32 SPIClass::writePixels size is BYTES. In MSBFIRST mode it swaps
      // each native RGB565 uint16_t to high-byte-first wire order. In contrast,
      // writeBytes sends the source bytes unchanged. Do not pre-swap pixels.
      spi_.writePixels(pixels, evenCount * uint32_t(sizeof(uint16_t)));
      pixels += evenCount;
    }
    if (count != evenCount) writeOnePixel(*pixels);
  }
};

// Convenience interface for an existing update loop. The caller has already
// initialized both displays and supplies at least w*h native RGB565 pixels.
// This only reasserts the four GPIO modes/idle levels; it does NOT reset or
// reinitialize either controller. A persistent BroadcastDisplay object can
// instead call begin() once and writeRect() repeatedly to avoid that small cost.
inline bool broadcastEyePixels(SPIClass &spi, uint32_t hz,
                               int leftCS, int leftDC, int rightCS, int rightDC,
                               int x, int y, int w, int h,
                               const uint16_t *pixels) {
  if (x < 0 || y < 0 || w <= 0 || h <= 0 || x >= 240 || y >= 240 ||
      w > 240 - x || h > 240 - y ||
      leftCS < 0 || leftCS > 48 || leftDC < 0 || leftDC > 48 ||
      rightCS < 0 || rightCS > 48 || rightDC < 0 || rightDC > 48) return false;
  BroadcastDisplay display(spi, hz, uint8_t(leftCS), uint8_t(leftDC),
                           uint8_t(rightCS), uint8_t(rightDC));
  if (!display.begin()) return false;
  return display.writeRect(uint16_t(x), uint16_t(y), uint16_t(w), uint16_t(h),
                           pixels, size_t(w) * size_t(h));
}
}
