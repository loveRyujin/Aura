class Aura < Formula
  desc "Modern TUI PDF and ebook reader with AI assistant and hybrid RAG"
  homepage "https://github.com/loveRyujin/Aura"
  version "__VERSION__"
  license "MIT"

  depends_on "poppler"

  on_macos do
    on_arm do
      url "https://github.com/loveRyujin/Aura/releases/download/__TAG__/aura-macos-arm64.tar.gz"
      sha256 "__MACOS_ARM64_SHA256__"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/loveRyujin/Aura/releases/download/__TAG__/aura-linux-x86_64.tar.gz"
      sha256 "__LINUX_X86_64_SHA256__"
    end
  end

  def install
    bin.install "aura"
  end

  test do
    assert_match "Aura", shell_output("#{bin}/aura --help")
  end
end
